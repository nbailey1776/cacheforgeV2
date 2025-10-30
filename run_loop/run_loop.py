import sys, os
sys.path.append(os.path.abspath("../src"))

# --- Limit all threadpools (BLAS, OpenMP, NumExpr, etc.) ---
for var in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[var] = "1"

import os
import re
import time
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from typing import Any
from llm_provider import LLMProvider

from RAG import ExperimentRAG
from PromptGeneratorReduced import PolicyPromptGenerator
from LLMMemory import HybridMemory
import common

import multiprocessing as mp



# --- Limit number of processes to common.max_core ---
MAX_WORKERS = common.max_core

# Optional: use 'spawn' to avoid inheriting threads from parent
try:
    mp.set_start_method("spawn")
except RuntimeError:
    pass
# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────



workloads = common.get_workloads_dict(common.workloads_json_path)

if getattr(common, "few_workloads", False):
    keep = getattr(common, "few_workloads_list", [])
    if isinstance(keep, str):
        keep = [x.strip() for x in re.split(r"[,\\s]+", keep) if x.strip()]
    if keep:
        workloads = {k: v for k, v in workloads.items() if k in keep}

workload_name = "\n".join(sorted(workloads.keys()))


def _read_safe(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception:
        return "// [code unavailable]"
    
def _sp_task(args):
    exe_path_str, workload_name, sp_index, sp_weight, trace_path_str, warmup, sim = args
    try:
        out = common.run_policy(Path(exe_path_str), trace_path=Path(trace_path_str),
                         warmup_instructions=int(warmup), simulation_instructions=int(sim))
        metrics = common.parse_ipc_and_hit_rates(out)  # from common.py
        return {
            "ok": True,
            "workload": workload_name,
            "index": sp_index,
            "weight": sp_weight,
            "trace": trace_path_str,
            "metrics": metrics
        }
    except Exception as e:
        return {
            "ok": False,
            "workload": workload_name,
            "index": sp_index,
            "weight": sp_weight,
            "trace": trace_path_str,
            "error": str(e)
        }

def _build_sp_tasks_for_policy(exe: Path, workloads_dict: Dict[str, Dict[str, Any]],
                               warmup: int, sim: int) -> List[tuple]:
    """
    Build tasks for ALL simpoints that have a non-null 'trace'.
    This satisfies: 'run all checkpoints that have a trace address'.
    """
    tasks = []
    for wname, wdata in workloads_dict.items():
        simpoints = common.normalize_simpoint_weights(wdata.get("simpoints", []))  # filters to those with 'trace' and normalizes
        if not simpoints:
            continue
        for sp in simpoints:
            # normalize_simpoint_weights guarantees only entries with 'trace'
            tasks.append((
                str(exe),                # exe path
                wname,                   # workload name
                int(sp["index"]),        # simpoint index
                float(sp["_norm_weight"]),
                str(sp["trace"]),        # trace path
                warmup,
                sim
            ))
    return tasks
            
def code_hash(s: str) -> str:
    return sha256(s.encode("utf-8")).hexdigest()

def sanitize(name: str) -> str:
    print("     3. 🔧 [Sanitize] Cleaning policy name\n")
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()

def parse_policy_content(text: str,) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    def _extract(pattern: str):
        m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else None

    name = _extract(r"##\s*Policy\s*Name\s*\n(.*?)\n")
    desc = _extract(r"##\s*Policy\s*Description\s*\n(.*?)\n")
    code = _extract(r"```cpp\s*(.*?)\s*```")
    return name, desc, code

def parse_policy_sections(text: str):
    hdr_re = re.compile(r"^##\s*(.+?)\s*$", re.MULTILINE)
    matches = list(hdr_re.finditer(text))
    sections = {}
    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        sections[title.lower()] = text[start:end].strip()

    name = sections.get("policy name", "")
    desc = sections.get("policy description", "")
    impl = sections.get("c++ implementation", "")
    code_match = re.search(r"```cpp\s*(.*?)\s*```", impl, flags=re.DOTALL | re.IGNORECASE)
    code = code_match.group(1).strip() if code_match else None

    sto = sections.get("minimum storage overhead", "")
    storage_kb = None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", sto)
    if m:
        try:
            storage_kb = float(m.group(1))
        except Exception:
            storage_kb = None

    smbd = sections.get("storage-method + storage-breakdown", "")
    smbd_lines = [ln.strip() for ln in smbd.splitlines() if ln.strip()]
    storage_method = smbd_lines[0] if smbd_lines else ""
    storage_breakdown = "\n".join(smbd_lines[1:]) if len(smbd_lines) > 1 else ""
    storage_note = (storage_method + ("\n" + storage_breakdown if storage_breakdown else "")).strip() or None

    if not name or not desc or not code:
        return None, None, None, None, None
    return name, desc, code, storage_kb, storage_note

def _summarize_diagnostics(stderr: str, max_head: int = 10, max_tail: int = 5, max_errors: int = 5) -> dict:
    lines = stderr.splitlines()
    head = "\n".join(lines[:max_head])
    tail = "\n".join(lines[-max_tail:]) if lines else ""
    errors_only = [l for l in lines if ("error:" in l) or ("undefined reference" in l)]
    errors_snippet = "\n".join(errors_only[:max_errors]) if errors_only else ""
    kind = "compile_error"
    if any("undefined reference" in l for l in lines) or "ld returned 1 exit status" in stderr:
        kind = "link_error"
    return {"kind": kind, "errors": errors_snippet, "head": head, "tail": tail}

def compile_policy(cc: Path) -> Path:
    print(f"     4. 🔨 [Compile] Compiling: {cc.name}\n")
    exe = cc.with_suffix(".out")
    res = subprocess.run(
        [
            "g++",
            "-Wall",
            "-std=c++17",
            "-fno-diagnostics-color",
            "-fmax-errors=5",
            f"-I{common.INCLUDE_DIR}",
            str(cc),
            common.LIB_PATH,
            "-o",
            str(exe),
        ],
        text=True,
        capture_output=True
    )
    if res.returncode != 0:
        diag = _summarize_diagnostics(res.stderr)
        # Persist full logs for offline debugging
        log_dir = common.OUT_DIR / "logs"
        log_dir.mkdir(exist_ok=True, parents=True)
        stamp = int(time.time())
        (log_dir / f"{cc.stem}.{stamp}.stderr.log").write_text(res.stderr, encoding="utf-8")
        (log_dir / f"{cc.stem}.{stamp}.stdout.log").write_text(res.stdout or "", encoding="utf-8")
        # Raise a compact message for the caller
        compact = diag["errors"] or (diag["head"] + ("\n...\n" + diag["tail"] if diag["tail"] else ""))
        raise RuntimeError(f"{diag['kind']} for {cc.name}:\n{compact[:2000]}")
    return exe

def build_explore_prompt(
    rag: ExperimentRAG,
    workload_names: str,
    code_template: str,
    top_k: int = 2,
    include_impl: bool = True,         
    max_code_chars: int = 6000        
) -> str:
    rows = rag.get_top_by_metric("ALL", metric=common.SCORE, top_n=top_k)
    blocks = []
    for r in rows:
        impl_block = ""
        if include_impl:
            code = _read_safe(r["cpp_file_path"])
            if max_code_chars and len(code) > max_code_chars:
                code = code[:max_code_chars] + "\n// [truncated for prompt size]\n"
            impl_block = f"Implementation:\n```cpp\n{code}\n```\n"

        blocks.append(
            f"## Baseline Policy\n"
            f"Name: {r['policy']}\n"
            f"Description:\n{r['policy_description']}\n\n"
            f"Results (average across all workloads): IPC={r['ipc']:.6f}, TOTAL={r['total_hit_rate']:.6f}\n"
            f"{impl_block}"
        )

    header = (
        "The following SPEC2006 workloads are under consideration:\n"
        f"{workload_names}\n\n"
        "You are in EXPLORATION mode.\n"
        f"- Read the two baseline {'policies below (code and results)' if include_impl else 'summaries below (no code provided)'}.\n"
        "- Brainstorm internally: Propose 3–4 distinct new LLC replacement policy ideas (target different access/locality patterns). one sentence each.\n"
        "- Choose the single most promising NEW design and implement it.\n"
        "- Follow the strict 5-section output format; include exactly one ```cpp code block in section 3.\n\n"
    )
    template = (
        f"C++ implementation template to fill:\n{code_template}\n\n"
    )
    return header + "\n".join(blocks) + "\n" + template

def build_exploit_prompt(prev_name: str,
                         prev_desc: str,
                         prev_code: str,
                         lineage_block: str,
                         code_template: str,
                         include_prev_code: bool = True,
                         max_code_chars: int = 6000) -> str:
    header = (
        "You are in EXPLOITATION mode.\n"
        "- Do NOT create a brand-new policy; refine the previous design ONLY.\n"
        "- Keep the high-level behavior and interfaces intact; make targeted improvements.\n"
        "- Use the lineage results to identify weaknesses and tune heuristics/parameters.\n"
        "- Follow the strict 5-section output format; include exactly one ```cpp code block in section 3.\n\n"
    )
    prev_code_block = ""
    if include_prev_code:
        code_to_show = prev_code[:max_code_chars] + ("\n// [truncated]\n" if len(prev_code) > max_code_chars else "")
        prev_code_block = f"Previous iteration code:\n```cpp\n{code_to_show}\n```\n\n"

    prev = (
        f"Previous policy (to improve): {prev_name}\n"
        f"Description:\n{prev_desc}\n\n"
        f"{prev_code_block}"
    )
    lineage = (lineage_block + "\n\n") if lineage_block else ""
    template = f"C++ implementation template reminder:\n{code_template}\n"
    return header + lineage + prev + template

# ──────────────────────────────────────────────────────────────────────────────
# Main Feedback Loop with Memory
# ──────────────────────────────────────────────────────────────────────────────
def main():

    # 1) Setup RAG and PromptGenerator
    rag = ExperimentRAG(common.DB_PATH)
    conn = sqlite3.connect(common.DB_PATH)
    common.ensure_experiments_schema(conn)
    prompt_gen = PolicyPromptGenerator(common.DB_PATH)
    llm = LLMProvider(
        provider=common.LLM_PROVIDER,
        openai_api_key=common.OPENAI_API_KEY,
        host=(common.OLLAMA_HOST if common.OLLAMA_MODE == "local" else None),
        mode=(common.OLLAMA_MODE if common.LLM_PROVIDER == "ollama" else "local"),
        hpc_hosts=(common.HPC_OLLAMA_HOSTS if common.OLLAMA_MODE == "hpc" else None),
        hpc_ports=(common.HPC_OLLAMA_PORTS if common.OLLAMA_MODE == "hpc" else None),
        default_model=common.MODEL,
        default_mem_model=common.MEM_MODEL,
        default_embed_model=(common.OPENAI_EMBED_MODEL if common.LLM_PROVIDER=="openai" else common.OLLAMA_EMBED_MODEL),
    )

    mem_enabled = bool(getattr(common, "memory_enable", True))
    memory = None
    if mem_enabled:
        memory = HybridMemory(
            llm=llm,
            model=common.MODEL,
            memory_path=common.MEMORY_PATH,
            max_tokens=7000,
            ephemeral_max_tokens=1600,
            summary_max_tokens=1200,
            compress_threshold_tokens=900,
            retrieve_k=5,
            use_embeddings=True,
            memory_model=common.MEM_MODEL,
        )

    common.OUT_DIR.mkdir(parents=True, exist_ok=True)
    if mem_enabled:
        common.MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    top_policies = rag.get_top_by_metric("ALL", metric=common.SCORE, top_n=5)
    best_score = top_policies[0]["score"] if top_policies else 0.0
   
    print(f"     📈 [Init] Starting best {common.SCORE}: {best_score:.6f}")

    prev_name = prev_desc = prev_code = None
    current_score = best_score


    code_template = prompt_gen._get_code_template()
    lineage_id = None
    exploitation_budget = 0
    exploration = True
    seen_hashes = set() 
    ver = 0
    i=0
    while True:
        ver = 0 if exploration else ver + 1
        if i >= common.ITERATIONS:
            break

        if i == 0 or exploration:
            # EXPLORATION: show baselines (no code for Ollama), do not use lineage_block here
            no_baselines = not rag.get_top_by_metric("ALL", metric=common.SCORE, top_n=1)
            if no_baselines:
                prompt = (
                    "No baseline policy data is available yet. You are in EXPLORATION mode.\n"
                    f"Workloads:\n{workload_name}\n\n"
                    "Propose 3–4 distinct ideas, then implement the most promising one.\n"
                    "Strict 5-section output with exactly one ```cpp block in section 3.\n\n"
                    f"C++ template:\n{code_template}\n\n"
                )
            else:
                prompt = build_explore_prompt(
                    rag,
                    workload_name,
                    code_template,
                    top_k=2
                )

            messages = [
                {"role": "system", "content": common.system_prompt},
                {"role": "user", "content": prompt}
            ]
            used_memory = False

        else:
            # EXPLOITATION: refine previous design; lineage is used here
            if current_score > prev_best:
                feedback = (
                    f"Great! Policy improved average {common.SCORE} from {prev_best:.6f} to {current_score:.6f}. "
                    f"Please refine further—retain winning ideas and simplify if possible."
                )
            else:
                feedback = (
                    f"Policy average {common.SCORE} was {current_score:.6f}, not better than {prev_best:.6f}. "
                    f"Try parameter retuning, insertion/bypass tweaks, and reducing noise."
                )

            lineage_block = memory.render_lineage_block(lineage_id, k=6) if (mem_enabled and memory and lineage_id) else ""
            prompt = build_exploit_prompt(
                prev_name or "N/A",
                prev_desc or "N/A",
                prev_code or "// N/A",
                lineage_block,
                code_template
            )

            if mem_enabled and memory is not None:
                used_memory = True
                memory.add_event("feedback", feedback, severity="info")
                messages = memory.build_messages(system_prompt=common.system_prompt, user_prompt=prompt, retrieve_k=5)
            else:
                messages = [
                    {"role": "system", "content": common.system_prompt},
                    {"role": "user", "content": prompt}
                ]
                used_memory = False
            


        if exploration:
            iter_mode = "exploration (no-memory)"
        else:
            iter_mode = "exploitation (with-memory)" if used_memory else "exploitation (no-memory)"

        print(f"     1. 📤 [LLM] Iteration {i}: Sending prompt to model - {iter_mode}")
        temp = 1 if exploration else 0.75
        text = llm.chat(
            messages=messages,
            model=common.MODEL,
            temperature=temp,
            num_ctx=8192,      # used on Ollama path only
            max_tokens=8000    # ensures non-null and keeps outputs concise
        )
        provider_name = common.LLM_PROVIDER
        print(f"     2. 📥 [LLM] Response received from {provider_name.capitalize()}\n")







        # 6) Parse LLM output
        name, desc, code, storage_kb_est, storage_note = parse_policy_sections(text)
        if not (name and desc and code):
            print(f"❌ [Parse] Missing required sections at iter {i}. Skipping.\n")
            prev_name = prev_name or "N/A"
            prev_desc = prev_desc or "N/A"
            prev_code = prev_code or "N/A"

            #snippet = text[:300].replace("\n", " ")
            #if mem_enabled and memory:
            #    memory.add_event("format_violation", f"Parse failed at iter {i}. Got: {snippet}", severity="warn")
            #    memory._save()

            if not exploration:
                exploitation_budget -= 1
                if exploitation_budget <= 0:
                    exploration = True
                    lineage_id = None
            i += 1
            continue

        h = code_hash(code)
        if h in seen_hashes:
            print(f"⚠️  [Duplicate] Iteration {i}: code hash already seen; skipping evaluation.\n")

            #if mem_enabled and memory:
            #    memory.add_event("duplicate", f"Duplicate policy code detected at iter {i}; skipping.", severity="warn")
            #    memory._save()
            if not exploration:
                exploitation_budget -= 1
                if exploitation_budget <= 0:
                    exploration = True
                    lineage_id = None
            i += 1
            continue
        seen_hashes.add(h)



        # 7) Write, compile, run
        base = sanitize(f"{name}  v{ver}")
        cc = common.OUT_DIR / f"{i:03}_{base}.cc"
        cc.write_text(code, encoding="utf-8")

        try:
            exe = compile_policy(cc)
        except Exception as e:
            err = str(e)
            print(f"❌ [Compile Error for {name}]\n{err}\n")

            if mem_enabled and memory:
                memory.record_experiment(
                    iteration=i,
                    policy_name=name,
                    policy_desc=desc,
                    results=[],              # no results
                    compile_ok=False,
                    lineage_id=lineage_id,
                    code_path=str(cc),
                    code_hash=code_hash(code),
                )
                memory.add_event("compile_error", err, severity="error")
                memory._save()

            if not exploration:
                exploitation_budget -= 1
                if exploitation_budget <= 0:
                    exploration = True
                    lineage_id = None

            i += 1
            continue




        # Run all simpoints with traces in parallel and aggregate per workload
        tasks = _build_sp_tasks_for_policy(exe, workloads, warmup=int(common.WARMUP_INST), sim=int(common.SIM_INST))
        accum: Dict[str, Dict[str, float]] = {}  # workload -> weighted sums

        if not tasks:
            print("      [!] No simpoint tasks found; check json/workloads.json")
        else:
            with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(_sp_task, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futures), 1):
                    res = fut.result()
                    if not res.get("ok"):
                        wl = res.get("workload", "<unknown>")
                        msg = res.get("error", "unknown error")
                        print(f"      [!] {name} → {wl}/sp{res.get('index')} FAILED: {msg}")
                        #if mem_enabled and memory:
                        #    memory.add_event("runtime_error", f"{name} on {wl} sp{res.get('index')}: {msg}", severity="error")
                        #    memory._save()
                        continue

                    wl = res["workload"]
                    w  = float(res["weight"])
                    m  = res["metrics"]  # {'ipc', 'total_hit_rate', 'load_hit_rate', 'rfo_hit_rate', 'prefetch_hit_rate', 'writeback_hit_rate'}

                    if wl not in accum:
                        accum[wl] = {
                            "ipc_h_inv": 0.0, "total_hit_rate": 0.0, "load_hit_rate": 0.0,
                            "rfo_hit_rate": 0.0, "prefetch_hit_rate": 0.0, "writeback_hit_rate": 0.0
                        }

                    eps = 1e-12
                    accum[wl]["ipc_h_inv"]          += w / max(eps, float(m["ipc"]))
                    accum[wl]["total_hit_rate"]     += w * float(m["total_hit_rate"])
                    accum[wl]["load_hit_rate"]      += w * float(m["load_hit_rate"])
                    accum[wl]["rfo_hit_rate"]       += w * float(m["rfo_hit_rate"])
                    accum[wl]["prefetch_hit_rate"]  += w * float(m["prefetch_hit_rate"])
                    accum[wl]["writeback_hit_rate"] += w * float(m["writeback_hit_rate"])

                    print(f"      [+] {name} → {wl}/sp{res['index']} w={w:.3f} "
                        f"TOTAL={m['total_hit_rate']:.6f} LOAD={m['load_hit_rate']:.6f} "
                        f"RFO={m['rfo_hit_rate']:.6f} PREF={m['prefetch_hit_rate']:.6f} "
                        f"WB={m['writeback_hit_rate']:.6f} IPC={m['ipc']:.6f}")

                    if idx % 10 == 0 or idx == len(futures):
                        print(f"      progress: {idx}/{len(futures)}")
        # Persist per-workload aggregated rows to DB and build results for scoring/memory
        results = []
        for wl, metrics in accum.items():
            wl_ipc = (1.0 / accum[wl]["ipc_h_inv"]) if accum[wl]["ipc_h_inv"] > 0 else 0.0
            common.upsert_experiment_row(
                conn,
                workload=wl,
                policy=name,
                policy_description=desc,
                cpp_file_path=str(cc),
                metrics={
                "ipc":               float(wl_ipc),
                "total_hit_rate":    float(metrics["total_hit_rate"]),
                "load_hit_rate":     float(metrics["load_hit_rate"]),
                "rfo_hit_rate":      float(metrics["rfo_hit_rate"]),
                "prefetch_hit_rate": float(metrics["prefetch_hit_rate"]),
                "writeback_hit_rate":float(metrics["writeback_hit_rate"]),
                },
                score_func=common.default_score_func,
                storage_kb_override=(float(storage_kb_est) if storage_kb_est is not None else None),
                storage_note_override=storage_note
            )
            print(f"      [=] {name} → {wl} (weighted) → "
                f"TOTAL={metrics['total_hit_rate']:.6f} "
                f"LOAD={metrics['load_hit_rate']:.6f} "
                f"RFO={metrics['rfo_hit_rate']:.6f} "
                f"PREF={metrics['prefetch_hit_rate']:.6f} "
                f"WB={metrics['writeback_hit_rate']:.6f} "
                f"IPC={wl_ipc:.6f}")
            results.append((wl, metrics["total_hit_rate"], wl_ipc))

        ipc_list = [(1.0 / accum[w]["ipc_h_inv"]) if accum[w]["ipc_h_inv"] > 0 else 0.0 for w in accum]
        if ipc_list:
            eps = 1e-12
            vals = [max(eps, v) for v in ipc_list]
            hm_ipc = len(vals) / sum((1.0 / v) for v in vals)
        else:
            hm_ipc = 0.0

        # Build and insert the single “ALL” row (average across workloads)
        if accum:
            n_wl = len(accum)
            def avg(key: str) -> float:
                return sum(float(accum[w][key]) for w in accum) / n_wl
            all_metrics = {
                "ipc":               hm_ipc,
                "total_hit_rate":    avg("total_hit_rate"),
                "load_hit_rate":     avg("load_hit_rate"),
                "rfo_hit_rate":      avg("rfo_hit_rate"),
                "prefetch_hit_rate": avg("prefetch_hit_rate"),
                "writeback_hit_rate":avg("writeback_hit_rate"),
            }
        else:
            all_metrics = {
                "ipc": 0.0, "total_hit_rate": 0.0, "load_hit_rate": 0.0,
                "rfo_hit_rate": 0.0, "prefetch_hit_rate": 0.0, "writeback_hit_rate": 0.0,
            }

        print(f"✅ [Result] Iteration {i}: {name} → "
            f"avg TOTAL={all_metrics['total_hit_rate']:.6f} | "
            f"avg LOAD={all_metrics['load_hit_rate']:.6f} | "
            f"avg RFO={all_metrics['rfo_hit_rate']:.6f} | "
            f"avg PREF={all_metrics['prefetch_hit_rate']:.6f} | "
            f"avg WB={all_metrics['writeback_hit_rate']:.6f} | "
            f"avg IPC={all_metrics['ipc']:.6f}")

        common.upsert_experiment_row(
            conn,
            workload="ALL",
            policy=name,
            policy_description=desc,
            cpp_file_path=str(cc),
            metrics={
            "ipc":               float(all_metrics["ipc"]),
            "total_hit_rate":    float(all_metrics["total_hit_rate"]),
            "load_hit_rate":     float(all_metrics["load_hit_rate"]),
            "rfo_hit_rate":      float(all_metrics["rfo_hit_rate"]),
            "prefetch_hit_rate": float(all_metrics["prefetch_hit_rate"]),
            "writeback_hit_rate":float(all_metrics["writeback_hit_rate"]),
            },
            score_func=common.default_score_func,
            storage_kb_override=(float(storage_kb_est) if storage_kb_est is not None else None),
            storage_note_override=storage_note
        )


        # Keep your loop’s scalars for memory/feedback
        #current_score  = all_metrics["total_hit_rate"]
        current_score = all_metrics["ipc"]
        prev_best = best_score
        improved = current_score > best_score

        if exploration:
            exploration = False
            exploitation_budget = 3 + (2 if improved else 0)
            lineage_id = f"{sanitize(name)}_seed_iter_{i}"
            if improved:
                best_score = current_score
        else:
            if improved:
                best_score = current_score
                exploitation_budget += 2
            exploitation_budget -= 1
            if exploitation_budget <= 0:
                exploration = True
                lineage_id = None

        
        results_list=results
        if mem_enabled and memory:
            memory.record_experiment(
                iteration=i,
                policy_name=name,
                policy_desc=desc,
                results=results_list,
                compile_ok=True,
                lineage_id=lineage_id,
                code_path=str(cc),
                code_hash=code_hash(code),
            )

        # 9) Prepare for next iteration
        prev_name, prev_desc, prev_code = name, desc, code

        if mem_enabled and memory:
            memory._save()

        i += 1
        if i >= common.ITERATIONS:
            break
        #if best_score > 0 and (current_score > prev_best * 1.1):
        #    break

    prompt_gen.close()
    rag.close()
    conn.close()

if __name__ == "__main__":
    main()
