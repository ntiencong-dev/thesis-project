# NLVS Agent Skills

Project skills for Cursor Agent working on the KV260 thesis pipeline.

## Skills

| Skill | Auto-invoke? | Use when |
|-------|--------------|----------|
| [nlvs-session-bootstrap](nlvs-session-bootstrap/SKILL.md) | **Yes** (ambient) | Start of any thesis/NLVS task |
| [nlvs-agent-context](nlvs-agent-context/SKILL.md) | On request / end of session | Update `AGENT_CONTEXT.md` |
| [nlvs-vitis-quantize](nlvs-vitis-quantize/SKILL.md) | On request | Docker PTQ, xmodel, compile |
| [nlvs-kv260-deploy](nlvs-kv260-deploy/SKILL.md) | On request | Board rsync, smoke test, benchmark |
| [nlvs-awq-arm](nlvs-awq-arm/SKILL.md) | On request | CLIP/BLIP text AWQ, RAM |
| [nlvs-architecture](nlvs-architecture/SKILL.md) | On request | Design, explain, choose strategy |
| [nlvs-vcu-hls](nlvs-vcu-hls/SKILL.md) | On request | **P1 VCU + P2 preprocess + P3 peak ingest** on KV260 |
| [nlvs-vcu-allegro](nlvs-vcu-allegro/SKILL.md) | On request | **Allegro VCU runtime** — `/dev/allegroDecodeIP`, OMX fail, firmware tradeoff |
| [nlvs-stage2-rerank](nlvs-stage2-rerank/SKILL.md) | On request | FILIP vs ITM tradeoffs, slow rerank, tuning |
| [nlvs-filip-benchmark](nlvs-filip-benchmark/SKILL.md) | On request | **FILIP vs ITM ablation** — benchmark protocol, P@5, thesis table |
| [nlvs-blip-itm](nlvs-blip-itm/SKILL.md) | On request | **BLIP-1 ITM research on KV260** — gates, score_itm, latency/RAM/quality |
| [nlvs-benchmark-report](nlvs-benchmark-report/SKILL.md) | After benchmark | Parse JSON → update AGENT_CONTEXT §6 |
| [nlvs-route-a](nlvs-route-a/SKILL.md) | On request | **Hoàn thiện Route A** — checklist, gates, milestone order |
| [nlvs-e2e-workflow](nlvs-e2e-workflow/SKILL.md) | On request | **E2E workflow** — áp dụng research → index → search trên KV260 |
| [nlvs-profiling](nlvs-profiling/SKILL.md) | On request | Bottleneck latency/RAM, micro-benchmark, fix priority |

## Cursor rule (bắt buộc)

`.cursor/rules/nlvs-bootstrap.mdc` — `alwaysApply: true` trong repo này.

## Cách dùng hiệu quả (cho bạn)

### 1. Mở đúng workspace

Mở folder **`thesis-project`** làm root workspace (không mở `/home/tienc`). Skills + rule chỉ load khi Cursor nhận diện project.

### 2. Prompt mẫu theo tình huống

| Bạn muốn | Gõ trong chat (tiếng Việt/Anh đều được) |
|----------|----------------------------------------|
| Tiếp tục thesis | *"Đọc AGENT_CONTEXT, bootstrap, cho biết việc tiếp theo"* |
| Fix quantize | *"Dùng skill vitis-quantize, fix vision_deploy CALIB_MISMATCH"* |
| Deploy board | *"Theo nlvs-kv260-deploy, rsync và smoke test"* |
| AWQ CLIP text | *"Chạy awq RN50 text theo nlvs-awq-arm"* |
| Sau benchmark | *"Parse benchmark_results.json, cập nhật AGENT_CONTEXT §6"* |
| Giải thích kiến trúc | *"Giải thích 2 text encoder theo nlvs-architecture"* |
| Hoàn thiện Route A | *"Dùng nlvs-route-a — còn gì để done Route A?"* |
| Chạy E2E đầy đủ | *"Dùng nlvs-e2e-workflow — chạy pipeline index→search"* |
| Streamlit demo board | *"bash kv260/board/run_streamlit.sh filip"* |
| Bottleneck / chậm | *"Dùng nlvs-profiling phân tích benchmark board"* |
| FILIP vs ITM ablation | *"Dùng nlvs-filip-benchmark — benchmark stage-2 FILIP vs ITM"* |
| BLIP ITM trên board | *"Dùng nlvs-blip-itm — nghiên cứu ITM trên KV260"* |
| VCU / HLS / P3 peak ingest | *"Dùng nlvs-vcu-hls — probe và run_e2e_p3_bench.sh (baseline vs p3)"* |
| Allegro VCU / OMX fail | *"Dùng nlvs-vcu-allegro — probe_allegro_vcu.sh, giải thích fallback OpenCV"* |
| AttnPool torch vs numpy | *"bash kv260/board/run_attnpool_ablation.sh"* |

**Mẹo:** Nhắc tên skill (`nlvs-vitis-quantize`) nếu agent không tự load — hoặc `@` mention file skill trong chat.

### 3. Luồng session chuẩn

```
Bạn: "Tiếp tục NLVS"
  → Rule bootstrap → đọc AGENT_CONTEXT + verify artifacts
  → Agent báo blocker + plan

Bạn: "Làm đi"
  → Agent chạy lệnh, theo dõi log

Bạn: "Cập nhật context"
  → nlvs-agent-context → AGENT_CONTEXT + logs/sessions/
```

### 4. Khi agent lệch context

1. *"Stop. Đọc lại AGENT_CONTEXT và pipeline_status.json"*  
2. *"Chỉ làm bước X, không đụng Y"*  
3. Paste output `ls checkpoints/*.done` hoặc log lỗi

### 5. Skills không thay thế bạn

- Long job (AdaQuant 4h): agent start Docker + hướng dẫn monitor; bạn `tail -f` log  
- Board: cần SSH/rsync tới KV260 thật  
- Commit/PR: chỉ khi bạn yêu cầu rõ

## How agents discover skills

Cursor loads skills from `.cursor/skills/<name>/SKILL.md`. The `description` field in YAML frontmatter drives when the agent applies each skill.

`nlvs-session-bootstrap` omits `disable-model-invocation` so it can load at session start when working in this repo.

## Maintenance

After pipeline or deploy milestones, run workflow in `nlvs-agent-context` to sync `AGENT_CONTEXT.md`.
