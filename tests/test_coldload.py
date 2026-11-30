import json
import os
import subprocess
import sys

import pytest

from vllm_network_storage_weight_loading_optimizer import make, storage
from vllm_network_storage_weight_loading_optimizer.loaders import LOADERS
from vllm_network_storage_weight_loading_optimizer.workloads import REGISTRY, TensorSpec, Workload, get


def tiny():
    t = [TensorSpec(f"layer.{i}.w", (64, 128)) for i in range(6)]
    t += [TensorSpec("scale", (4, 4), "F32"), TensorSpec("f8", (32, 32), "F8_E4M3")]
    return Workload("tiny", "test", "synthetic", t, shard_bytes=40_000)


def test_real_model_layouts_match_published_checkpoints():
    # Tensor counts and parameter totals of the complete models match the public checkpoints.
    assert len(REGISTRY["llama3.2-1b"].tensors) == 146
    assert len(REGISTRY["qwen3-0.6b"].tensors) == 310
    params = REGISTRY["llama3.2-1b"].nbytes // 2
    assert 1.23e9 < params < 1.24e9  # Llama-3.2-1B: 1.24B parameters (tied embeddings)
    assert 0.59e9 < REGISTRY["qwen3-0.6b"].nbytes // 2 < 0.61e9


def test_truncation_keeps_real_tensor_sizes():
    big = max(t.nbytes for t in get("llama3.1-70b-L1").tensors)
    assert big == 8192 * 28672 * 2
    moe = get("qwen3-30b-a3b-L2")
    experts = [t for t in moe.tensors if ".experts." in t.name]
    assert len(experts) == 2 * 128 * 3 and {t.nbytes for t in experts} == {768 * 2048 * 2}
    assert len(get("qwen3-30b-a3b-L3").tensors) == 3 * len(get("qwen3-30b-a3b-L1").tensors)


def test_generation_is_deterministic(tmp_path):
    w = tiny()
    a = make.write(w, str(tmp_path / "a"))
    b = make.write(w, str(tmp_path / "b"))
    assert a["tensors"] == b["tensors"]
    assert len(a["files"]) > 1  # sharding happened


@pytest.mark.parametrize("loader", ["safetensors", "safetensors-prefetch", "safetensors-bytes",
                                    "reference-pread", "runai-streamer", "fastsafetensors"])
def test_loader_passes_verification(tmp_path, loader):
    pytest.importorskip(LOADERS[loader]["pkg"])
    d = str(tmp_path / "tiny")
    make.write(tiny(), d)
    p = subprocess.run([sys.executable, "-m", "vllm_network_storage_weight_loading_optimizer.worker", "--loader", loader, "--dir", d],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-500:]
    r = json.loads(p.stdout)
    if r["error"] and "F8" in r["error"]:
        pytest.skip(f"{loader} does not support FP8: {r['error']}")
    assert r["error"] is None, r["error"]
    assert r["verify"]["ok"], r["verify"]
    assert r["tensors_loaded"] == len(tiny().tensors)


def test_verification_catches_corruption(tmp_path):
    d = str(tmp_path / "tiny")
    make.write(tiny(), d)
    f = os.path.join(d, sorted(x for x in os.listdir(d) if x.endswith(".safetensors"))[0])
    with open(f, "r+b") as h:
        h.seek(-10, 2)
        h.write(b"\xff" * 10)
    p = subprocess.run([sys.executable, "-m", "vllm_network_storage_weight_loading_optimizer.worker", "--loader", "safetensors", "--dir", d],
                       capture_output=True, text=True, timeout=300)
    assert json.loads(p.stdout)["verify"]["ok"] is False


def test_resident_fraction(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(os.urandom(4 << 20))
    storage.warm_cache([str(p)])
    assert storage.resident_fraction([str(p)]) > 0.99
    storage.drop_cache([str(p)])
    assert storage.resident_fraction([str(p)]) < 0.05


def test_profile_parsing():
    p = storage.get_profile("net:1ms:300:16")
    assert (p.latency, p.bw_mbps, p.inflight, p.cold) == ("1ms", 300.0, 16, True)


def test_doctor_reads_headers_and_advises(tmp_path):
    from vllm_network_storage_weight_loading_optimizer import doctor
    d = str(tmp_path / "tiny")
    make.write(tiny(), d)
    info = doctor.read_headers(d)
    assert info["tensors"] == len(tiny().tensors) and info["files"] > 1
    host = doctor.inspect_host(d)
    m = {"ceiling": {"gbps": 2.0}, "trials": {
        "safetensors": {"loader": "safetensors", "opts": {}, "gbps": 1.0, "efficiency": 0.5, "anon_multiple": 0.0},
        "runai-streamer": {"loader": "runai-streamer", "opts": {}, "gbps": 1.9, "efficiency": 0.95, "anon_multiple": 1.0},
        "fastsafetensors": {"error": "OOM-killed: "}}}
    lines, best = doctor.advise(info, host, m)
    assert best == "runai-streamer"
    assert any("runai-streamer" in l for l in lines)
    fix = doctor.fix_block(d, info, host, m, best)
    assert any("--load-format runai_streamer" in l for l in fix) and any("Gi" in l for l in fix)
    assert any("OOM-killed" in l and "fastsafetensors" in l for l in lines)
    assert any("Storage is the bottleneck" in l for l in lines)


def test_memlimit_kills_over_limit_allocation():
    import subprocess
    from vllm_network_storage_weight_loading_optimizer.memlimit import MemLimit
    try:
        cg = MemLimit(256 << 20).__enter__()
    except OSError:
        pytest.skip("no writable memory cgroup")
    try:
        p = subprocess.run([sys.executable, "-c", "b = bytearray(600 << 20); b[::4096] = b'x' * len(b[::4096])"],
                           preexec_fn=cg.preexec, capture_output=True)
        assert p.returncode != 0 and cg.stats()["oom_killed"]
    finally:
        cg.__exit__(None, None, None)


def _host(limit_gib):
    return {"container_limit": int(limit_gib * 2**30), "mem_bytes": 64 << 30, "mem_available": 60 << 30,
            "fpr_active": False, "fs": "ext4", "read_ahead_kb": "128", "thp": "[always]"}


def test_doctor_prefers_leaner_loader_when_speed_ties():
    from vllm_network_storage_weight_loading_optimizer import doctor
    info = {"bytes": 4 << 30, "max_tensor_bytes": 300 << 20}
    m = {"ceiling": {"gbps": 1.0}, "trials": {
        "safetensors-prefetch": {"loader": "safetensors-prefetch", "opts": {}, "gbps": 0.97, "efficiency": 0.97,
                                 "anon_multiple": 0.2},
        "runai-streamer": {"loader": "runai-streamer", "opts": {}, "gbps": 1.0, "efficiency": 1.0, "anon_multiple": 1.0}}}
    lines, best = doctor.advise(info, _host(32), m)
    assert best == "safetensors-prefetch" and "within 5%" in lines[0]
    m["trials"]["safetensors-prefetch"]["gbps"] = 0.8  # clearly slower: speed wins
    assert doctor.advise(info, _host(32), m)[1] == "runai-streamer"


def test_doctor_bounded_runai_fits_tight_container():
    from vllm_network_storage_weight_loading_optimizer import doctor
    info = {"bytes": 4 << 30, "max_tensor_bytes": 300 << 20}
    buf = doctor.runai_buffer(info, 3 << 30)
    assert buf == 768 << 20
    assert doctor.runai_buffer({"max_tensor_bytes": 900 << 20}, 3 << 30) >= 900 << 20
    m = {"ceiling": {"gbps": 0.5}, "trials": {
        "safetensors": {"loader": "safetensors", "opts": {}, "gbps": 0.05, "efficiency": 0.1, "anon_multiple": 0.0},
        "runai-streamer": {"loader": "runai-streamer", "opts": {}, "gbps": 0.48, "efficiency": 0.96, "anon_multiple": 1.0},
        "runai-streamer[memory_limit=%d]" % buf: {"loader": "runai-streamer", "opts": {"stream": True, "memory_limit": buf},
                                                 "gbps": 0.45, "efficiency": 0.9, "anon_multiple": 0.2,
                                                 "anon_bytes": 700 << 20}}}
    lines, best = doctor.advise(info, _host(3), m)
    assert m["trials"][best]["opts"].get("memory_limit") == buf
    fix = doctor.fix_block("/m", info, _host(3), m, best)
    assert f"export RUNAI_STREAMER_MEMORY_LIMIT={buf}" in fix
    assert doctor.need_bytes(m["trials"][best], 400 << 30) < 2 << 30  # independent of model size


def test_doctor_workers_multiply_copying_loaders_only():
    from vllm_network_storage_weight_loading_optimizer import doctor
    info = {"bytes": 4 << 30, "max_tensor_bytes": 300 << 20}
    lazy = {"loader": "safetensors", "opts": {}, "anon_multiple": 0.0}
    runai2 = {"loader": "runai-streamer", "opts": {}, "anon_multiple": 2.0}  # measured over 2 workers
    assert doctor.need_bytes(lazy, info["bytes"], 2) == 2 * doctor.BASE
    assert doctor.need_bytes(runai2, info["bytes"], 2) == 2 * doctor.BASE + 8 * 2**30
    assert doctor.runai_buffer(info, 8 << 30, workers=4) == 512 << 20
    capped = {"loader": "runai-streamer", "opts": {"stream": True, "memory_limit": 512 << 20}, "anon_bytes": 1 << 30}
    assert doctor.need_bytes(capped, 400 << 30, 4) == 4 * doctor.BASE + (2 << 30)


def test_workers_run_concurrently_and_sum_memory(tmp_path):
    from vllm_network_storage_weight_loading_optimizer import runner
    d = str(tmp_path / "tiny")
    make.write(tiny(), d)
    r = runner._worker("safetensors-bytes", d, {}, 300, True, workers=2)
    assert not r.get("error") and r["workers"] == 2 and len(r["per_worker_seconds"]) == 2
    assert r["verify"]["ok"]


def test_k8s_job_manifest_round_trips_as_yaml():
    yaml = pytest.importorskip("yaml")
    from vllm_network_storage_weight_loading_optimizer import k8s
    kw = dict(image="vllm/vllm-openai:v0.23.0", pvc="models", model_path="qwen", memory="64Gi", workers=8,
              node_selector={"node.kubernetes.io/instance-type": "p5en.48xlarge"})
    doc = yaml.safe_load(k8s.render(**kw))
    assert doc == k8s.job_manifest(**kw)
    c = doc["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["limits"]["memory"] == "64Gi" and "--workers 8" in c["command"][2]
    assert "/models/qwen" in c["command"][2]


def test_vllm_support_reads_flags_from_source(tmp_path):
    from vllm_network_storage_weight_loading_optimizer import doctor
    new = tmp_path / "new"
    (new / "config").mkdir(parents=True)
    (new / "config" / "load.py").write_text(
        'SafetensorsLoadStrategy: TypeAlias = Literal["lazy", "eager", "prefetch"]\n'
        'formats = ["safetensors", "runai_streamer", "fastsafetensors"]\n')
    old = tmp_path / "old"
    old.mkdir()
    (old / "config.py").write_text('formats = ["safetensors", "runai_streamer"]\n')
    vn, vo = doctor.vllm_support(str(new)), doctor.vllm_support(str(old))
    assert doctor.supported("safetensors-prefetch", vn) and doctor.supported("fastsafetensors", vn)
    assert not doctor.supported("safetensors-prefetch", vo) and not doctor.supported("fastsafetensors", vo)
    assert doctor.supported("runai-streamer", vo) and doctor.supported("anything", None)


def test_visible_gpus_counts_cuda_visible_devices(monkeypatch):
    from vllm_network_storage_weight_loading_optimizer import doctor
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert doctor.visible_gpus() == 4
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert doctor.visible_gpus() == 0


def test_doctor_flags_runai_on_many_small_moe_tensors():
    from vllm_network_storage_weight_loading_optimizer import doctor
    host = {"container_limit": None, "mem_bytes": 512 << 30, "mem_available": 500 << 30,
            "fpr_active": False, "fs": "nfs4", "read_ahead_kb": "15360", "thp": "[always]"}
    m = {"ceiling": {"gbps": 1.0}, "trials": {
        "safetensors": {"loader": "safetensors", "opts": {}, "gbps": 0.2, "efficiency": 0.2, "anon_multiple": 0.0},
        "runai-streamer": {"loader": "runai-streamer", "opts": {}, "gbps": 0.95, "efficiency": 0.95,
                           "anon_multiple": 1.0}}}
    moe = {"bytes": 160 << 30, "max_tensor_bytes": 1 << 30, "tensors": 75_944, "median_tensor_bytes": 2 << 20}
    dense = {**moe, "tensors": 700, "median_tensor_bytes": 200 << 20}
    assert any("model-streamer#225" in l for l in doctor.advise(moe, host, m)[0])
    assert not any("model-streamer#225" in l for l in doctor.advise(dense, host, m)[0])


def test_worker_budget_stops_slow_loads(tmp_path):
    from vllm_network_storage_weight_loading_optimizer import runner
    d = str(tmp_path / "tiny")
    make.write(tiny(), d)
    files = runner.loader_files("safetensors", d)
    r = runner._worker("safetensors", d, {}, 300, False, budget=0.2, watch=files)  # imports alone take longer
    assert r.get("partial") or "no measurable progress" in r.get("error", "")
    r = runner._worker("safetensors", d, {}, 300, False, budget=120, watch=files)
    assert not r.get("error") and not r.get("partial") and r["seconds"] > 0
