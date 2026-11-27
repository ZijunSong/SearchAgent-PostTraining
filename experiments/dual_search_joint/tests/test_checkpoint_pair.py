"""§17 acceptance: pair checkpoint atomicity/rollback, A3 provenance,
freeze-hash stability, config gates for the five arms."""

import json
from pathlib import Path

import pytest

from common.config import ConfigError, load_config
from training.checkpoints import (
    PairCheckpointError,
    PairCheckpointStore,
    a3_combine_manifest,
    validate_initial_pair_manifest,
)


BASE = Path(__file__).resolve().parent.parent


class TestArmConfigs:
    def test_all_five_arms_resolve(self):
        for arm in ("frozen", "s1_only", "s2_only", "independent_combine", "joint"):
            cfg = load_config(BASE / "configs" / "base.yaml", arm=arm)
            assert cfg["experiment"]["arm"] == arm

    def test_frozen_rejects_training(self):
        with pytest.raises(ConfigError):
            load_config(BASE / "configs" / "base.yaml", arm="frozen",
                        overrides=["training.train_s1=true"])

    def test_s1_only_rejects_s2_training(self):
        with pytest.raises(ConfigError):
            load_config(BASE / "configs" / "base.yaml", arm="s1_only",
                        overrides=["training.train_s2=true"])

    def test_joint_requires_both(self):
        with pytest.raises(ConfigError):
            load_config(BASE / "configs" / "base.yaml", arm="joint",
                        overrides=["training.train_s1=false"])

    def test_independent_combine_must_not_train(self):
        with pytest.raises(ConfigError):
            load_config(BASE / "configs" / "base.yaml", arm="independent_combine",
                        overrides=["training.train_s1=true"])

    def test_cli_dotlist_override(self):
        cfg = load_config(BASE / "configs" / "base.yaml", arm="joint",
                          overrides=["experiment.seed=7", "training.group_size=4"])
        assert cfg["experiment"]["seed"] == 7
        assert cfg["training"]["group_size"] == 4

    def test_unknown_arm_rejected(self):
        with pytest.raises(ConfigError):
            load_config(BASE / "configs" / "base.yaml", arm="a5")


class TestPairCheckpoints:
    def test_commit_and_resume(self, tmp_path):
        store = PairCheckpointStore(tmp_path, arm="joint", seed=42)
        store.save_pair(0, None, None, "s1-0", "s2-0", "m", "r", "b",
                        extra={"protocol_revision": "v1"})
        assert store.resume_state() == (1, store.load_pair(0))

    def test_refuses_overwrite(self, tmp_path):
        store = PairCheckpointStore(tmp_path, arm="joint", seed=42)
        store.save_pair(0, None, None, "s1-0", "s2-0", "m", "r", "b")
        with pytest.raises(PairCheckpointError, match="already exists"):
            store.save_pair(0, None, None, "s1-1", "s2-1", "m", "r", "b")

    def test_rollback_ignores_uncommitted(self, tmp_path):
        """Crash after saving one side only -> resume rolls back to the last
        committed pair, never 'latest S1 + latest S2' (§14.1)."""
        store = PairCheckpointStore(tmp_path, arm="joint", seed=42)
        store.save_pair(0, None, None, "s1-0", "s2-0", "m", "r", "b")
        # simulate a half-committed later pair: staging left behind, no manifest
        stage = store.staging / "pair_000001"
        (stage / "s1").mkdir(parents=True)
        (stage / "s1" / "adapter.bin").write_bytes(b"x")
        nxt, manifest = store.resume_state()
        assert nxt == 1
        assert manifest["outer_iteration"] == 0  # rolled back to the committed one

    def test_manifest_records_pair_versions(self, tmp_path):
        store = PairCheckpointStore(tmp_path, arm="joint", seed=42)
        entry = store.save_pair(5, None, None, "s1-5", "s2-5", "m", "r", "b")
        assert entry["s1_behavior_version"] == "s1-5"
        assert entry["s2_behavior_version"] == "s2-5"
        assert entry["checkpoint_status"] == "committed"


class TestA3Provenance:
    def _init_manifest(self, tmp_path):
        return {
            "protocol_revision": "v1",
            "s1": {"init_path": "/init/s1", "adapter_dir": "/init/s1/adapter",
                   "files_hash": {"adapter.bin": "INIT_S1_HASH"}},
            "s2": {"init_path": "/init/s2", "adapter_dir": "/init/s2/adapter",
                   "files_hash": {"adapter.bin": "INIT_S2_HASH"}},
        }

    def _run_manifest(self, arm, seed=42, partner_hash="INIT_S2_HASH"):
        return {
            "arm": arm, "seed": seed, "run_dir": f"/runs/{arm}",
            "final_s1_checkpoint": f"/runs/{arm}/s1",
            "final_s1_files_hash": {"x": arm + "_s1"},
            "final_s2_checkpoint": f"/runs/{arm}/s2",
            "final_s2_files_hash": {"x": arm + "_s2"},
            "fixed_partner": {
                "s2": {"source": "initial", "files_hash": {"adapter.bin": partner_hash}},
                "s1": {"source": "initial", "files_hash": {"adapter.bin": "INIT_S1_HASH"}},
            },
        }

    def test_valid_composition(self, tmp_path):
        out = tmp_path / "a3.json"
        m = a3_combine_manifest(out, self._run_manifest("s1_only"),
                                self._run_manifest("s2_only"),
                                self._init_manifest(tmp_path), seed=42)
        assert m["composition"]["post_combine_updates"] is False
        assert m["composition"]["s1_from"]["arm"] == "s1_only"
        assert out.is_file()

    def test_rejects_wrong_arms(self, tmp_path):
        with pytest.raises(PairCheckpointError, match="s1_only"):
            a3_combine_manifest(tmp_path / "a.json", self._run_manifest("joint"),
                                self._run_manifest("s2_only"),
                                self._init_manifest(tmp_path), 42)
        with pytest.raises(PairCheckpointError, match="s2_only"):
            a3_combine_manifest(tmp_path / "b.json", self._run_manifest("s1_only"),
                                self._run_manifest("joint"),
                                self._init_manifest(tmp_path), 42)

    def test_rejects_seed_mismatch(self, tmp_path):
        with pytest.raises(PairCheckpointError, match="seed"):
            a3_combine_manifest(tmp_path / "c.json", self._run_manifest("s1_only", 42),
                                self._run_manifest("s2_only", 43),
                                self._init_manifest(tmp_path), 42)

    def test_rejects_partner_not_initial(self, tmp_path):
        """S1ᴬ must have trained against S2₀ — a drifted partner hash cannot
        masquerade as independent_combine (§17 A3 provenance)."""
        bad = self._run_manifest("s1_only", partner_hash="SOME_TRAINED_HASH")
        with pytest.raises(PairCheckpointError, match="S2₀"):
            a3_combine_manifest(tmp_path / "d.json", bad,
                                self._run_manifest("s2_only"),
                                self._init_manifest(tmp_path), 42)

    def test_init_manifest_validation(self):
        with pytest.raises(PairCheckpointError):
            validate_initial_pair_manifest({"s1": {}})
        ok = self._init_manifest(None)
        validate_initial_pair_manifest(ok)


class TestFreezeSemantics:
    def test_frozen_side_not_saved_but_referenced(self, tmp_path):
        """A2's checkpoint: s2 saved, s1 referenced as initial (frozen side)."""
        s2_dir = tmp_path / "s2_adapter"
        s2_dir.mkdir()
        (s2_dir / "adapter.bin").write_bytes(b"s2")
        store = PairCheckpointStore(tmp_path, arm="s2_only", seed=42)
        entry = store.save_pair(1, None, s2_dir, "s1-0", "s2-1", "m", "r", "b")
        assert entry["s1_checkpoint"]["source"] == "initial_reference_only"
        assert "checkpoint" in entry["s2_checkpoint"]
        # A1: the reverse
        s1_dir = tmp_path / "s1_adapter"
        s1_dir.mkdir()
        (s1_dir / "adapter.bin").write_bytes(b"s1")
        store2 = PairCheckpointStore(tmp_path / "2", arm="s1_only", seed=42)
        e2 = store2.save_pair(1, s1_dir, None, "s1-1", "s2-0", "m", "r", "b")
        assert e2["s2_checkpoint"]["source"] == "initial_reference_only"
        assert "checkpoint" in e2["s1_checkpoint"]

    def test_budget_protocol_tables(self):
        from training.budgets import protocol_e_split, protocol_p_table

        p = protocol_p_table(100)
        assert p["frozen"] == {"collected": 0, "s1_updated": 0, "s2_updated": 0}
        assert p["s1_only"] == {"collected": 100, "s1_updated": 100, "s2_updated": 0}
        assert p["independent_combine"] == {"collected": 200, "s1_updated": 100,
                                            "s2_updated": 100}
        assert p["joint"] == {"collected": 100, "s1_updated": 100, "s2_updated": 100}
        e = protocol_e_split(100)
        assert e["independent_combine"] == 100 and e["s1_only"] == 50
