import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import thorbench.campaign as campaign
from thorbench.runtime import GpuError


def test_nvfp4_cases_keep_ple_on_disk_and_skip_impossible_layouts():
    cases = campaign.nvfp4_cases()
    ids = [c["id"] for c in cases]
    assert len(cases) == 10 and "qwen-nvfp4-no-mmap" not in ids
    assert {"qwen-nvfp4-baseline", "qwen-nvfp4-moe-cpu", "qwen-nvfp4-kv-q4", "qwen-nvfp4-mtp3"} <= set(ids)
    assert all(c["lazy"] == "on" and c["artifact"] == "nvfp4" and c["resident_gib"] == 70 for c in cases)


def test_pair_cases_are_baseline_and_mtp():
    assert [c["id"] for c in campaign.pair_cases("glm", "iq2")] == ["glm-iq2-baseline", "glm-iq2-mtp3"]


def test_delete_only_inside_model_store(tmp_path):
    store = tmp_path / "store"
    target = store / "models" / "qwen" / "q2" / "rev"
    target.mkdir(parents=True)
    (target / "f.gguf").write_bytes(b"GGUF")
    campaign.delete_tree(store, target)
    assert not target.exists()
    for bad in (store / "models", tmp_path, store / "models" / ".." / "elsewhere"):
        with pytest.raises(ValueError, match="refusing"):
            campaign.delete_tree(store, bad)


def record(case, speed, status="ok"):
    return {"case": {"id": case}, "status": status, "workload": {"id": "p512-o256-c1"},
            "summary": {"valid": True, "e2e_tps_median": speed}}


def test_best_case_needs_three_valid_repeats():
    records = [record("x-baseline", 20)] * 3 + [record("x-mtp3", 30)] * 3 + [record("x-fast", 90)]
    assert campaign.best_case(records, "x-baseline") == ["x-baseline", "x-mtp3"]
    assert campaign.best_case([], "x-baseline") == []


def test_isolated_records_errors_but_stops_on_gpu_failure(tmp_path):
    ctx = {"errors": {}, "out": tmp_path}
    assert campaign.isolated(ctx, "step", lambda: 1 / 0) is None
    assert "ZeroDivisionError" in json.loads((tmp_path / "errors.json").read_text())["step"]
    def broken():
        raise GpuError("dead")
    with pytest.raises(GpuError):
        campaign.isolated(ctx, "gpu", broken)


def test_main_must_finish_cleanly_before_campaign(tmp_path):
    args = SimpleNamespace(main=tmp_path / "main", out=tmp_path / "out", store=tmp_path, port=18080)
    (tmp_path / "main").mkdir()
    with pytest.raises(RuntimeError, match="not finished"):
        campaign.load_context(args)
    (tmp_path / "main" / "report.md").write_text("x")
    (tmp_path / "main" / "failure.json").write_text("{}")
    with pytest.raises(RuntimeError, match="not finished"):
        campaign.load_context(args)


def test_regression_refetches_and_deletes_comparison_quants_in_order(tmp_path, monkeypatch):
    calls = []
    ctx = {"errors": {}, "out": tmp_path, "store": tmp_path,
           "catalog": {(m, q): {"model": m, "quant": q} for m, q in
                       [("qwen", "q2"), ("qwen", "iq4"), ("glm", "iq1m"), ("qwen", "q4"), ("glm", "iq2")]}}
    monkeypatch.setattr(campaign, "fetch", lambda ctx, item: calls.append(("fetch", item["quant"])))
    monkeypatch.setattr(campaign, "artifact_root", lambda store, item: item["quant"])
    monkeypatch.setattr(campaign, "delete_tree", lambda store, path: calls.append(("delete", path)))
    monkeypatch.setattr(campaign, "path_of", lambda ctx, m, q: f"/m/{m}/{q}.gguf")
    monkeypatch.setattr(campaign, "config_for", lambda ctx, model, artifacts, repeats=None: {
        "models": {model: {"artifacts": artifacts, "baseline_artifact": next(iter(artifacts))}}})
    monkeypatch.setattr(campaign, "stage", lambda ctx, config, name, cases, suite="screen", select="*":
                        calls.append(("stage", name, select)))
    campaign.regression(ctx, nvfp4={"qwen": "/m/q.gguf", "glm": "/m/g.gguf"})
    stages = [c[1] for c in calls if c[0] == "stage"]
    assert stages[:2] == ["regression/qwen-nvfp4-options", "regression/glm-reap50-nvfp4-options"]
    assert len(stages) == 9
    temp = [c[:2] for c in calls if c[0] != "stage" or "-gguf-" in str(c[2]) or c[2] == "*" and "pair" in c[1]]
    assert temp == [("fetch", "q4"), ("stage", "regression/qwen-q4-pair"), ("delete", "q4"),
                    ("fetch", "iq2"), ("stage", "regression/glm-iq2-pair"), ("delete", "iq2"),
                    ("fetch", "q2"), ("stage", "regression/qwen-q2"), ("delete", "q2"),
                    ("fetch", "iq4"), ("stage", "regression/qwen-iq4"), ("delete", "iq4"),
                    ("fetch", "iq1m"), ("stage", "regression/glm-iq1m"), ("delete", "iq1m")]
    assert ctx["errors"] == {}


def test_report_compares_main_and_regression(tmp_path):
    def state(directory, case, speed):
        path = Path(directory) / "state"
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{case}.json").write_text(json.dumps(record(case, speed)))
    main = tmp_path / "main"
    state(main / "qwen-1-options", "qwen-gguf-mtp3", 26.0)
    out = tmp_path / "campaign"
    state(out / "regression" / "qwen-iq3-options", "qwen-gguf-mtp3", 41.6)
    ctx = {"out": out, "stages": [str(out / "regression" / "qwen-iq3-options")], "errors": {"x": "boom"}}
    campaign.write_report(ctx, main)
    text = (out / "report.md").read_text()
    assert "| qwen-gguf-mtp3 | 26.0 | 41.6 | +60% | no |" in text and "- x: boom" in text


def test_campaign_report_requires_all_three_restarts_and_marks_missing_regression(tmp_path):
    main = tmp_path / "main"
    out = tmp_path / "campaign"
    main.mkdir()
    state = out / "screen" / "state"
    state.mkdir(parents=True)
    for case, speeds in (("unstable", [35, 44, 42]), ("stable", [41, 42, 43])):
        for repeat, speed in enumerate(speeds, 1):
            row = record(case, speed)
            row = {**row, "repeat": repeat, "summary": {**row["summary"], "concurrency": 1}}
            (state / f"{case}-{repeat}.json").write_text(json.dumps(row))
    campaign.write_report({"out": out, "stages": [], "errors": {}}, main)
    text = (out / "report.md").read_text()
    assert "| unstable | 42.0 | N/A | - | no |" in text
    assert "| stable | 42.0 | N/A | - | YES |" in text


def fake_item(model, quant, size=4, revision="r" * 40):
    return {"model": model, "quant": quant, "repo": f"o/{quant}", "revision": revision,
            "files": [{"path": f"{quant}/m.gguf", "size": size, "sha256": None}], "bytes": size}


def make_ctx(tmp_path, **extra):
    return {"out": tmp_path / "out", "store": tmp_path / "store", "port": 19890, "errors": {},
            "stages": [], "command": ["server"], "idle": None, "drop": False, **extra}


def test_disk_guard_and_fetch(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="disk"):
        campaign.ensure_disk(tmp_path, 10**18)
    monkeypatch.setattr(campaign, "download_candidate", lambda item, store: f"{store}/{item['quant']}")
    assert campaign.fetch({"store": tmp_path}, fake_item("qwen", "q4")).endswith("q4")


def test_nvfp4_source_lists_checkpoint_files():
    siblings = [SimpleNamespace(rfilename=n, size=s, lfs=None) for n, s in
                [("README.md", 5), (".gitattributes", 1), ("config.json", 7), ("model-1.safetensors", 9),
                 ("pass3-hope/model-1.safetensors", 9)]]
    api = SimpleNamespace(model_info=lambda repo, files_metadata: SimpleNamespace(
        id=repo, sha="s" * 40, siblings=siblings))
    item = campaign.nvfp4_source("qwen", api)
    assert item["quant"] == "nvfp4-src" and [f["path"] for f in item["files"]] == [
        "config.json", "model-1.safetensors"]


def test_convert_runs_container_writes_marker_and_deletes_source(tmp_path, monkeypatch):
    source = fake_item("qwen", "nvfp4-src")
    ctx = make_ctx(tmp_path, nvfp4_sources={"qwen": source})
    ctx["out"].mkdir()
    src_root = campaign.artifact_root(ctx["store"], source)
    commands = []
    monkeypatch.setattr(campaign, "fetch", lambda ctx, item: src_root.mkdir(parents=True))
    monkeypatch.setattr(campaign, "ensure_disk", lambda store, needed: None)
    monkeypatch.setattr(campaign, "build_image", lambda target, out, folder: "img")
    monkeypatch.setattr(campaign, "capture", lambda cmd, timeout=10: commands.append(cmd))
    monkeypatch.setattr(campaign, "delete_tree", lambda store, path: None if "convert-tmp" in str(path)
                        else __import__("shutil").rmtree(path))
    monkeypatch.setattr(campaign, "GIB", 1)
    def convert(cmd, log, timeout):
        commands.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"G" * 64)
    monkeypatch.setattr(campaign, "logged_command", convert)
    path = campaign.convert_nvfp4(ctx, "qwen")
    assert path.endswith(campaign.NVFP4["qwen"]["file"]) and src_root.exists()  # kept for vLLM/SGLang
    run_cmd = commands[0]
    assert "--memory" in run_cmd and "--outtype" in run_cmd and str(src_root) in run_cmd
    assert "--use-temp-file" in run_cmd and "--fp8-as-q8" not in run_cmd and any(a.startswith("TMPDIR=") for a in run_cmd)
    assert "--no-mtp" in run_cmd  # qwen: MTP head comes from the separate draft
    assert campaign.convert_nvfp4(ctx, "qwen") == path  # Marker: no second conversion.


def test_convert_rejects_implausible_output(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path, nvfp4_sources={"qwen": fake_item("qwen", "nvfp4-src")})
    ctx["out"].mkdir()
    for name, value in [("fetch", lambda c, i: None), ("ensure_disk", lambda s, n: None),
                        ("build_image", lambda t, o, folder: "img"), ("capture", lambda c, timeout=10: None),
                        ("logged_command", lambda c, l, timeout: None)]:
        monkeypatch.setattr(campaign, name, value)
    with pytest.raises(RuntimeError, match="plausible"):
        campaign.convert_nvfp4(ctx, "qwen")


def test_phase_b_order_isolation_and_disk_hygiene(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path, selected=[{**fake_item("qwen", "q2"), "role": "alternative"},
                                       {**fake_item("qwen", "iq3"), "role": "baseline"}],
                   catalog={("qwen", "q4"): fake_item("qwen", "q4"), ("glm", "iq2"): fake_item("glm", "iq2")},
                   nvfp4_sources={"qwen": fake_item("qwen", "nvfp4-src"), "glm": fake_item("glm", "reap50-nvfp4-src")})
    ctx["out"].mkdir()
    events = []
    monkeypatch.setattr("thorbench.runtime.recover_memory", lambda: None)
    monkeypatch.setattr(campaign, "delete_tree", lambda store, path: events.append(("delete", Path(path).parts[-2])))
    monkeypatch.setattr(campaign, "convert_nvfp4", lambda ctx, model: (_ for _ in ()).throw(RuntimeError("no torch")))
    monkeypatch.setattr(campaign, "fetch", lambda ctx, item: events.append(("fetch", item["quant"])))
    monkeypatch.setattr(campaign, "path_of", lambda ctx, m, q: f"/m/{q}")
    monkeypatch.setattr(campaign, "stage", lambda ctx, config, name, cases, **kw: events.append(("stage", name)))
    for name in ("connection_diagnosis", "nemoclaw_block", "fp4_local_block", "strata_qwen_block", "strata_glm_block"):
        monkeypatch.setattr(campaign, name, lambda *a, name=name, **k: events.append(("block", name)))
    assert campaign.phase_b(ctx) == {}
    assert events[0] == ("block", "connection_diagnosis") and events[1] == ("delete", "q2")
    assert ("delete", "iq3") not in events
    blocks = [e[1] for e in events if e[0] == "block"]
    assert blocks == ["connection_diagnosis", "nemoclaw_block", "fp4_local_block", "strata_qwen_block",
                      "strata_glm_block"]
    pairs = [e for e in events if e[0] != "block"][-6:]
    assert pairs == [("fetch", "q4"), ("stage", "qwen-q4-pair"), ("delete", "q4"),
                     ("fetch", "iq2"), ("stage", "glm-iq2-pair"), ("delete", "iq2")]
    assert "no torch" in ctx["errors"]["qwen-nvfp4-convert"] and "glm-nvfp4-convert" in ctx["errors"]


def test_run_nvfp4_full_stage_for_finalists(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    names = []
    monkeypatch.setattr(campaign, "path_of", lambda ctx, m, q: f"/m/{q}")
    def stage(ctx, config, name, cases, suite="screen", select="*"):
        names.append((name, suite, select))
        return [record("qwen-nvfp4-baseline", 30)] * 3 + [record("qwen-nvfp4-mtp3", 45)] * 3
    monkeypatch.setattr(campaign, "stage", stage)
    campaign.run_nvfp4(ctx, "qwen", "/m/nvfp4.gguf")
    assert names[1:] == [("qwen-nvfp4-3-full-qwen-nvfp4-baseline", "full", ["qwen-nvfp4-baseline"]),
                         ("qwen-nvfp4-3-full-qwen-nvfp4-mtp3", "full", ["qwen-nvfp4-mtp3"])]


def test_config_for_sets_repeats_and_glm_directio(tmp_path):
    ctx = make_ctx(tmp_path)
    config = campaign.config_for(ctx, "glm", {"iq2": "/m/iq2", "mtp": "/m/mtp"}, repeats=1)
    assert config["benchmark"]["repeats"] == 1 and config["models"]["glm"]["load_mode"] == "dio"
    assert config["models"]["glm"]["baseline_artifact"] == "iq2"


def test_campaign_main_records_failure(tmp_path):
    code = campaign.main(["--main", str(tmp_path / "none"), "--out", str(tmp_path / "out"),
                          "--store", str(tmp_path)])
    assert code == 2 and "not finished" in (tmp_path / "out" / "failure.json").read_text()


def test_glm_reap50_nvfp4_gets_full_option_set_incl_moe():
    cases = campaign.nvfp4_cases("glm")
    ids = [c["id"] for c in cases]
    assert len(cases) == 11 and all(c["artifact"] == "reap50-nvfp4" and c["lazy"] == "off" for c in cases)
    assert {"glm-reap50-nvfp4-moe-cpu", "glm-reap50-nvfp4-moe-first8", "glm-reap50-nvfp4-moe-cache",
            "glm-reap50-nvfp4-mtp3", "glm-reap50-nvfp4-no-mmap"} <= set(ids)
    qwen = campaign.nvfp4_cases("qwen")
    assert {"qwen-nvfp4-moe-cpu", "qwen-nvfp4-moe-first8", "qwen-nvfp4-moe-cache"} <= {c["id"] for c in qwen}


def test_ladder_records_each_step_stops_at_first_failure_and_resumes(tmp_path, monkeypatch):
    import thorbench.verify as verify
    calls = []
    def fake(argv, log, timeout):
        calls.append(argv[0])
        Path(log).write_text("ok LOADED" if argv[0] != "boom" else "Traceback ...")
        if argv[0] == "boom":
            raise RuntimeError("command exited 1")
    monkeypatch.setattr(verify, "logged_command", fake)
    steps = [("a", ["one"], 5, None), ("b", ["boom"], 5, None), ("c", ["three"], 5, None)]
    record = verify.run_ladder(tmp_path, "rt", steps)
    assert not record["ok"] and [s["step"] for s in record["steps"]] == ["a", "b"]
    assert record["steps"][1]["status"] == "failed" and "Traceback" in record["steps"][1]["log_tail"]
    steps[1] = ("b", ["fixed"], 5, r"LOADED")
    record = verify.run_ladder(tmp_path, "rt", steps)
    assert record["ok"] and calls == ["one", "boom", "fixed", "three"]  # 'a' not re-run
    missing = verify.run_ladder(tmp_path, "rt2", [("x", ["one"], 5, r"NEVER")])
    assert "expected output" in missing["steps"][0]["detail"]


def test_self_reported_speed_is_parsed_and_labelled():
    import thorbench.verify as verify
    record = {"steps": [{"log_tail": "decode 12.0 tok/s"}, {"log_tail": "final: 19.6 tok/s"}]}
    assert verify.self_reported_speed(record) == 19.6
    assert verify.self_reported_speed({"steps": []}) is None


def test_nemoclaw_block_runs_pinned_ladder_then_measures_both_checkpoints(tmp_path, monkeypatch):
    import thorbench.verify as verify
    import thorbench.profile_vllm as profile_vllm
    ctx = make_ctx(tmp_path)
    ctx["out"].mkdir()
    ladders, staged, deleted = [], [], []
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, steps: ladders.append((name, steps)) or
                        {"ok": True, "steps": [{"step": s[0]} for s in steps]})
    monkeypatch.setattr(campaign, "ensure_disk", lambda store, n: None)
    monkeypatch.setattr(campaign, "engine_stage", lambda ctx, *a, **k: staged.append(k))
    monkeypatch.setattr(campaign, "delete_tree", lambda store, path: deleted.append(Path(path).name))
    monkeypatch.setattr(profile_vllm, "nemoclaw_profiles", lambda *args: None)
    edge = []
    monkeypatch.setattr(campaign, "edgellm_block", lambda ctx, model, ckpt: edge.append((model, ckpt)))
    ctx["errors"] = {}
    campaign.nemoclaw_block(ctx)
    assert edge and edge[0][0] == "qwen" and edge[0][1].endswith(campaign.NEMOCLAW_BASE_REV)
    study = [k for k in staged if k.get("suffix") == "-steps"][0]
    assert sorted(c["mtp"] for c in study["cases"]) == [0, 2, 2, 3, 4, 4]
    name, steps = ladders[0]
    assert [s[0] for s in steps] == ["clone", "build-images", "download-checkpoint", "prepare-fp8-hybrid"]
    assert campaign.NEMOCLAW[1][:12] in steps[0][1][-1]
    arts = staged[0]["artifacts"]
    assert arts["fp8hybrid"].endswith("-fp8hybrid") and arts["original"].endswith(campaign.NEMOCLAW_BASE_REV)
    assert [c["id"].rsplit("-", 2)[-2:] for c in staged[0]["cases"]][0] == ["nemoclaw", "recipe"]
    assert deleted == ["hf"]


def test_ladder_failure_is_recorded_and_raises_for_isolation(tmp_path, monkeypatch):
    import thorbench.verify as verify
    ctx = make_ctx(tmp_path, probe_image="sha256:p")
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, steps: {
        "ok": False, "steps": [{"step": "build-sm110", "detail": "nvcc: unsupported gpu architecture"}]})
    monkeypatch.setattr(campaign, "delete_tree", lambda store, path: None)
    with pytest.raises(RuntimeError, match="build-sm110"):
        campaign.strata_qwen_block(ctx)
    with pytest.raises(RuntimeError, match="build-sm110"):
        campaign.edgellm_block(ctx, "qwen", "/m/ckpt")


def test_ladders_pin_sources_and_target_sm110(tmp_path, monkeypatch):
    import thorbench.verify as verify
    seen = {}
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, steps: seen.update({name: steps}) or {"ok": True})
    ctx = make_ctx(tmp_path)
    verify.edgellm_ladder(ctx, {"qwen": "/m/q"}, name="edge-q")
    verify.strata_qwen_ladder(ctx, "sha256:probe")
    verify.strata_glm_ladder(ctx, "sha256:probe")
    edge = {s[0]: s for s in seen["edge-q"]}
    assert verify.EDGE_IMAGE in edge["pull-image"][1] and "tensorrt-edgellm[server]==0.11.1" in edge["install-wheel"][1][-1]
    assert "python3-venv" in edge["install-wheel"][1][-1]
    assert "--model-dir /m/q" in edge["build-qwen"][1][-1]
    qwen = {s[0]: s for s in seen["strata-qwen"]}
    assert verify.STRATA_QWEN[1] in qwen["clone"][1][-1] and "--build" in qwen["build-and-prepare"][1][-1]
    glm = {s[0]: s for s in seen["strata-glm"]}
    assert "CMAKE_CUDA_ARCHITECTURES=110" in glm["build-sm110"][1][-1]
    assert verify.STRATA_GLM_MODEL[1] in glm["download-reap50-q23"][1][-1]


def test_probe_engine_records_success_failure_and_missing_image(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    ctx = make_ctx(tmp_path, probes={})
    ctx["out"] = out
    def logged(argv, log, timeout):
        text = 'PROBE {"kernel_ok": true, "torch": "2.9", "arch_list": ["sm_110"]}' if "-c" in argv else "pulled"
        Path(log).write_text(text)
    monkeypatch.setattr(campaign, "logged_command", logged)
    monkeypatch.setattr(campaign, "capture", lambda cmd, timeout=10: {"returncode": 0, "output": "sha256:img\n"})
    ok = campaign.probe_engine(ctx, "vllm")
    assert ok["ok"] and ok["image"] == "sha256:img" and json.loads((out / "engine-vllm.json").read_text())["ok"]
    assert campaign.probe_engine(ctx, "vllm") is ok  # cached
    def broken(argv, log, timeout):
        Path(log).write_text("no kernel image is available for execution on the device")
        if "-c" in argv:
            raise RuntimeError("command exited 1")
    monkeypatch.setattr(campaign, "logged_command", broken)
    bad = campaign.probe_engine(ctx, "sglang")
    assert not bad["ok"] and "no kernel image" in bad["log_tail"]
    monkeypatch.setattr(campaign, "capture", lambda cmd, timeout=10: {"returncode": 1, "output": ""})
    missing = campaign.probe_engine(ctx, "vllm-nemoclaw")
    assert not missing["ok"] and "not available" in missing["reason"]
    with pytest.raises(RuntimeError, match="cannot run CUDA"):
        campaign.engine_stage(ctx, "glm", "sglang", "reap", "/m/r", 95)


def test_connection_diagnosis_changes_one_thing_per_variant(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    seen = {}
    monkeypatch.setattr(campaign, "path_of", lambda ctx, m, q: f"/m/{q}")
    monkeypatch.setattr(campaign, "stage", lambda ctx, config, name, cases, **kw: seen.update(
        config=config, name=name, cases=cases))
    campaign.connection_diagnosis(ctx)
    cases = {c["id"]: c for c in seen["cases"]}
    assert seen["config"]["benchmark"]["fresh_connections"] is False and seen["config"]["benchmark"]["repeats"] == 2
    assert all(c["moe"] == "cpu" for c in cases.values())
    assert cases["glm-conn-sse-ping-off"]["server_args"] == ["--sse-ping-interval", "-1"]
    assert cases["glm-conn-client-keepalive-600"]["client_keepalive_s"] == 600
    assert "server_args" not in cases["glm-conn-control"] and "client_fresh" not in cases["glm-conn-control"]


def test_extended_diagnosis_and_attempt_rates_count_every_retry(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    seen = {}
    monkeypatch.setattr(campaign, "path_of", lambda ctx, m, q: f"/m/{q}")
    monkeypatch.setattr(campaign, "stage", lambda ctx, config, name, cases, **kw: seen.update(config=config, cases=cases))
    campaign.connection_diagnosis_extended(ctx)
    assert {c["id"] for c in seen["cases"]} == {f"glm-conn-{n}" for n in campaign.EXTENDED_DIAG}
    assert seen["config"]["benchmark"]["repeats"] == 6
    for index, (case, status) in enumerate([("a", "failed"), ("a", "ok"), ("b", "ok"), ("b", "skipped")]):
        d = tmp_path / "d" / "attempts" / f"{index}"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"case": {"id": case}, "status": status}))
    assert campaign.attempt_rates(tmp_path / "d") == {"a": (1, 2), "b": (1, 1)}


def test_stop_never_deletes_downloads_but_completion_and_failure_do(tmp_path, monkeypatch):
    deleted = []
    monkeypatch.setattr(campaign, "delete_tree", lambda store, path: deleted.append(path))
    with pytest.raises(KeyboardInterrupt):
        with campaign.removed_after(tmp_path, "ckpt"):
            raise KeyboardInterrupt
    assert deleted == []
    with pytest.raises(RuntimeError):
        with campaign.removed_after(tmp_path, "ckpt"):
            raise RuntimeError("bench failed")
    with campaign.removed_after(tmp_path, "ckpt2"):
        pass
    assert deleted == ["ckpt", "ckpt2"]


def test_ladder_download_steps_are_forgotten_when_files_are_gone(tmp_path):
    (tmp_path / "verify").mkdir()
    rec = {"steps": [{"step": "clone", "status": "ok"}, {"step": "download-checkpoint", "status": "ok"},
                     {"step": "prepare-fp8-hybrid", "status": "ok"}]}
    (tmp_path / "verify" / "n.json").write_text(json.dumps(rec))
    campaign.forget_steps_without(tmp_path, "n", tmp_path / "missing" / "config.json",
                                  ("download-checkpoint", "prepare-fp8-hybrid"))
    assert [s["step"] for s in json.loads((tmp_path / "verify" / "n.json").read_text())["steps"]] == ["clone"]
