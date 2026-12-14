#!/usr/bin/env bash
# ==============================================================================
# KỊCH BẢN CLOUD CHÍNH THỨC: DỰNG ĐỦ 4 CSDL + CHẠY LẠI RQ4 (VIETLAWBERT FULL)
#                            + TÁCH 5 PHIẾU CHẤM MÙ + KIỂM TOÁN TOÀN VẸN
# ==============================================================================
# Cách dùng trên máy Cloud GPU (RTX 5060 Ti / RTX 4090):
#   bash scripts/run_cloud_rq4_calibration.sh
# Nếu 4 CSDL trên máy Cloud đã dựng xong và muốn chỉ chạy lại bước RQ4 + split:
#   BUILD_DATA=0 bash scripts/run_cloud_rq4_calibration.sh
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source ".env"
    set +a
fi

CHECKPOINT_PATH="${CHECKPOINT_PATH:-outputs/checkpoints/BAAI_bge-m3}"
RERANKER_MODEL="${RERANKER_MODEL:-BAAI/bge-reranker-v2-m3}"
GRAPH_MODE="${GRAPH_MODE:-grounded_bridge_ce}"
GRAPH_WEIGHT="${GRAPH_WEIGHT:-2.0}"
N_SAMPLES="${N_SAMPLES:-50}"
NUM_ANNOTATORS="${NUM_ANNOTATORS:-5}"
RATERS_PER_ITEM="${RATERS_PER_ITEM:-3}"
BUILD_DATA="${BUILD_DATA:-1}"
RESULTS_DIR="${RESULTS_DIR:-outputs/benchmark/results}"
SHEETS_DIR="${SHEETS_DIR:-outputs/calibration/sheets}"
LOG_DIR="${LOG_DIR:-outputs/logs}"
FLAG_FILE="${RESULTS_DIR}/RQ4_CALIBRATION_DONE.flag"

mkdir -p "$RESULTS_DIR" "$SHEETS_DIR" "$LOG_DIR"
rm -f "$FLAG_FILE"

DEVICE="${DEVICE:-$(python3 -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")' 2>/dev/null || echo cpu)}"

# Ép pha ingest mã hóa Qdrant bằng chính checkpoint VietLawBERT đã tinh chỉnh
export BASE_MODEL_NAME="./${CHECKPOINT_PATH#./}"

echo "=================================================================="
echo "VIETLAWBERT CLOUD RQ4 + HUMAN CALIBRATION PIPELINE"
echo "Thời gian bắt đầu : $(date)"
echo "Thiết bị          : ${DEVICE}"
echo "Checkpoint        : ${CHECKPOINT_PATH}"
echo "Cross-Encoder     : ${RERANKER_MODEL}"
echo "Graph / Weight    : ${GRAPH_MODE} (w=${GRAPH_WEIGHT}, Temporal=1)"
echo "Mẫu phân tầng     : ${N_SAMPLES} (60% VLQA-test + 20% Temporal + 20% Reference)"
echo "Chia phiếu BIBD   : ${NUM_ANNOTATORS} người × ${RATERS_PER_ITEM} lượt/câu"
echo "=================================================================="

if [ ! -d "$CHECKPOINT_PATH" ] || [ ! -f "${CHECKPOINT_PATH}/config.json" ]; then
    echo "[LỖI] Không tìm thấy checkpoint VietLawBERT tại '${CHECKPOINT_PATH}'."
    echo "      Hãy đồng bộ outputs/checkpoints/BAAI_bge-m3 từ máy cục bộ trước khi chạy."
    exit 1
fi

# ------------------------------------------------------------------------------
# BƯỚC 1: KHỞI ĐỘNG & DỰNG ĐỦ 4 CSDL (MongoDB, Elasticsearch, Neo4j, Qdrant)
# ------------------------------------------------------------------------------
echo ">>> [1/4] Bật 4 CSDL qua docker compose..."
if command -v docker &>/dev/null; then
    (docker compose up -d 2>/dev/null || docker-compose up -d 2>/dev/null) \
        || echo "  [!] docker compose không chạy được — đảm bảo 4 CSDL đang chạy sẵn."
    sleep 15
fi

if [ "$BUILD_DATA" = "1" ]; then
    echo ">>> [1b/4] Nạp đầy đủ 4 CSDL bằng checkpoint VietLawBERT (${BASE_MODEL_NAME})..."
    python3 -u -m main --phase build-data --device "$DEVICE"
fi

echo ">>> [1c/4] Cổng khóa 4 CSDL (chặn chạy RQ4 nếu bất kỳ kho nào thiếu dữ liệu)..."
python3 -u -m quality.database_inspection --verify-ready --min-docs 150000 --min-chunks 1300000

# ------------------------------------------------------------------------------
# BƯỚC 2: SAO LƯU BẢN RQ4 CŨ & CHẠY RQ4 CHÍNH THỨC TRÊN VIETLAWBERT FULL
# ------------------------------------------------------------------------------
if [ -f "${RESULTS_DIR}/rq4_llm_judge_sample_details.csv" ]; then
    BACKUP_DIR="${RESULTS_DIR}/pre_v4_full"
    mkdir -p "$BACKUP_DIR"
    cp -f "${RESULTS_DIR}"/rq4_llm_judge_* "$BACKUP_DIR/" 2>/dev/null || true
    echo ">>> Đã sao lưu kết quả RQ4 cũ vào: ${BACKUP_DIR}"
fi

echo ">>> [2/4] Chạy RQ4 chính thức (${N_SAMPLES} mẫu phân tầng, VietLawBERT Full + LLM-as-a-Judge 7 trường)..."
python3 -u -m benchmark.evaluate_rqs \
    --rq 4 \
    --split test \
    --n-samples "$N_SAMPLES" \
    --checkpoint-path "$CHECKPOINT_PATH" \
    --output-dir "$RESULTS_DIR" \
    --device "$DEVICE" \
    --reranker "$RERANKER_MODEL" \
    --graph-mode "$GRAPH_MODE" \
    --graph-weight "$GRAPH_WEIGHT" \
    --temporal-op 1 \
    --must-be-effective 0

# ------------------------------------------------------------------------------
# BƯỚC 3: TÁCH 5 PHIẾU CHẤM MÙ BIBD
# ------------------------------------------------------------------------------
echo ">>> [3/4] Tách ${NUM_ANNOTATORS} phiếu chấm mù cân bằng (BIBD)..."
rm -f "${SHEETS_DIR}"/annotator_*.csv
python3 -u -m eval.calibration split \
    --input "${RESULTS_DIR}/rq4_llm_judge_sample_details.csv" \
    --out-dir "$SHEETS_DIR" \
    --num-annotators "$NUM_ANNOTATORS" \
    --raters-per-item "$RATERS_PER_ITEM" \
    --seed 42

# ------------------------------------------------------------------------------
# BƯỚC 4: KIỂM TOÁN TOÀN VẸN CỨNG (0 CẮT CỤT, 0 RỖNG, 0 RÒ RỈ AI)
# ------------------------------------------------------------------------------
echo ">>> [4/4] Kiểm toán toàn vẹn bộ minh chứng JSON/CSV và ${NUM_ANNOTATORS} phiếu chấm mù..."
python3 -u -m eval.calibration verify \
    --llm-csv "${RESULTS_DIR}/rq4_llm_judge_sample_details.csv" \
    --llm-json "${RESULTS_DIR}/rq4_llm_judge_sample_details.json" \
    --sheets-dir "$SHEETS_DIR" \
    --expected-samples "$N_SAMPLES" \
    --num-annotators "$NUM_ANNOTATORS" \
    --raters-per-item "$RATERS_PER_ITEM"

date > "$FLAG_FILE"
echo "=================================================================="
echo "HOÀN TẤT 100% — SẴN SÀNG KÉO VỀ MÁY CỤC BỘ VÀ XÓA MÁY CLOUD"
echo "Tệp minh chứng JSON : ${RESULTS_DIR}/rq4_llm_judge_sample_details.json"
echo "Tệp minh chứng CSV  : ${RESULTS_DIR}/rq4_llm_judge_sample_details.csv"
echo "Bảng tóm tắt RQ4    : ${RESULTS_DIR}/rq4_llm_judge_summary.csv"
echo "5 phiếu chấm mù     : ${SHEETS_DIR}/annotator_01.csv .. annotator_0${NUM_ANNOTATORS}.csv"
echo "Cờ hoàn tất         : ${FLAG_FILE}"
echo "=================================================================="
