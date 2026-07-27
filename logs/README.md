# logs/

Mọi hoạt động của Agent / script đều ghi log vào đây.

## Cấu trúc

```
logs/
├── README.md                 ← file này
├── latest/                   ← symlink tới session gần nhất (tạo bằng script)
├── prune_YYYYMMDDTHHMMSSZ/   ← mỗi lần dọn repo
│   ├── prune.log
│   ├── before_du.txt
│   ├── after_du.txt
│   ├── verify_clip_rn50_diag.txt
│   └── verify_docker_images.txt
└── sessions/                 ← ghi chú từng phiên Agent
```

## Quy tắc cho Agent

1. **Mỗi session** — append 1 dòng vào `AGENT_CONTEXT.md` §10.
2. **Mỗi script chạy** — tạo thư mục `logs/<tên>_<timestamp>/` và ghi stdout/stderr.
3. **Benchmark / deploy board** — log vào `logs/benchmark_*` hoặc `logs/board_*`.
4. Không commit file log lớn (>10 MB) — thêm vào `.gitignore` nếu cần.

## Session hiện tại

- `prune_20260718T074844Z/` — dọn repo lần 1 (bị gián đoạn giữa chừng; xem `prune.log`).
- `sessions/20260718T074900Z_verification.md` — xác minh thông tin user + trạng thái repo.
