#!/usr/bin/env bash
# ==============================================================================
# VIETLAWBERT: MASTER AUTONOMOUS EXPERIMENT HARNESS
# Vị trí chuẩn: scripts/auto_cloud_runner.sh (độc lập hệ điều hành và vị trí clone)
# Flow: Chuẩn hóa môi trường Cloud -> Đồng bộ Code/Data -> Chạy Master Runner
#       -> Giám sát thời gian thực -> Tải toàn bộ Checkpoints & CSV -> Tự ngắt Cloud VM
# ==============================================================================
set -e

# Hỗ trợ truyền tham số động: ./scripts/auto_cloud_runner.sh <IP> <PORT> <USER> [PASS]
# Tuyệt đối không hardcode IP hay mật khẩu trong mã nguồn.
CLOUD_IP="${1:-${CLOUD_IP:-}}"
CLOUD_PORT="${2:-${CLOUD_PORT:-22}}"
CLOUD_USER="${3:-${CLOUD_USER:-root}}"
CLOUD_PASS="${4:-${CLOUD_PASS:-}}"
if [ -z "$CLOUD_IP" ]; then
  echo "Cách dùng: $0 <CLOUD_IP> [PORT] [USER] [PASS] (hoặc đặt biến môi trường CLOUD_IP)." >&2
  exit 1
fi
if [ -z "$CLOUD_PASS" ]; then
  read -r -s -p "Mat khau cloud (khong hien thi, KHONG commit vao file): " CLOUD_PASS
  echo
fi
REMOTE="${CLOUD_USER}@${CLOUD_IP}"

# Cài khóa SSH lên box MỘT LẦN (qua sshpass) → ~25 lệnh ssh/rsync phía sau chạy KEYLESS, khỏi hỏi mật khẩu từng cái.
if command -v sshpass >/dev/null 2>&1 && [ -n "$CLOUD_PASS" ]; then
  echo ">>> Cài khóa SSH lên box (một lần)..."
  sshpass -p "$CLOUD_PASS" ssh-copy-id -p "$CLOUD_PORT" -o StrictHostKeyChecking=no "$REMOTE" >/dev/null 2>&1 \
    && echo "    ✓ keyless sẵn sàng" || echo "    [!] ssh-copy-id lỗi — kiểm pass/port, hoặc sẽ bị hỏi mật khẩu từng lệnh."
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="${LOCAL_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# Tự động nhận diện nếu user là root thì đường dẫn là /root, còn lại là /home/user
if [ "$CLOUD_USER" = "root" ]; then
  REMOTE_DIR="/root/vietlawbert"
else
  REMOTE_DIR="/home/${CLOUD_USER}/vietlawbert"
fi

echo "=================================================================="
echo "      VIETLAWBERT: KHỞI ĐỘNG ĐIỀU PHỐI CLOUD GPU TỰ ĐỘNG"
echo "      Mục tiêu: Khai phá Triplet -> Huấn luyện MRL -> Đo RQ1-RQ4"
echo "      Máy chủ Cloud: ${REMOTE}:${CLOUD_PORT}"
echo "=================================================================="

# 0. KHỞI TẠO MÔI TRƯỜNG THIẾT YẾU TRÊN CLOUD GPU
echo ">>> [0/5] Đồng bộ gói môi trường, sửa mirror và nạp thư viện bổ trợ..."
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} bash -c "'
  # Kiểm tra nếu là root thì chạy lệnh trực tiếp, không cần gọi sudo
  SUDO_CMD=\"\"
  if command -v sudo &>/dev/null; then
    SUDO_CMD=\"echo \\\"${CLOUD_PASS}\\\" | sudo -S\"
  fi

  eval \$SUDO_CMD sed -i \"s|http://apt-mirror.apt-mirror.svc.cluster.local/|http://|g\" /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null || true
  eval \$SUDO_CMD apt-get update -y -qq || true
  eval \$SUDO_CMD apt-get install -y -qq rsync tmux tesseract-ocr
  pip install --break-system-packages --quiet sentencepiece protobuf scipy pandas pyarrow
'"

# 1. ĐỒNG BỘ MÃ NGUỒN VÀ DỮ LIỆU LÊN CLOUD (CHẶN TRIỆT ĐỂ FILE NẶNG)
echo ">>> [1/5] Đang đồng bộ mã nguồn tinh gọn lên máy ảo Cloud..."
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} "mkdir -p ${REMOTE_DIR}/data ${REMOTE_DIR}/outputs/artifacts/triplets ${REMOTE_DIR}/outputs/benchmark/results ${REMOTE_DIR}/outputs/checkpoints ${REMOTE_DIR}/outputs/models ${REMOTE_DIR}/outputs/logs/experiments"

# Đẩy mã nguồn và tệp triplets sạch (BỎ CỜ -z, BỔ SUNG ĐẦY ĐỦ CÁC CỜ --exclude)
rsync -avP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  --exclude "venv" \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude "*.pyc" \
  --exclude "outputs/models" \
  --exclude "outputs/checkpoints" \
  --exclude "outputs/logs" \
  --exclude "data" \
  --exclude "*.tar*" \
  --exclude "*.gz" \
  --exclude "*.zip" \
  --exclude "outputs/benchmark/results" \
  --exclude "outputs/artifacts/triplets" \
  --exclude "outputs/artifacts/graph_embeddings_128d.parquet" \
  --exclude "outputs/artifacts/triplets/dry_run_triplets.parquet" \
  --exclude "graphify-out" \
  --exclude "*.pdf" \
  ${LOCAL_DIR}/ ${REMOTE}:${REMOTE_DIR}/

# 1a. ĐẨY SHARD CRAWL lên box — ưu tiên ${LOCAL_DIR}/data/raw_shards (đa nền tảng), có thể ghi đè qua LOCAL_SHARDS.
if [ -z "${LOCAL_SHARDS:-}" ]; then
  if [ -d "${LOCAL_DIR}/data/raw_shards" ]; then
    LOCAL_SHARDS="${LOCAL_DIR}/data/raw_shards"
  elif [ -d "/mnt/data/vietlawbert_data/raw_shards" ]; then
    LOCAL_SHARDS="/mnt/data/vietlawbert_data/raw_shards"
  else
    LOCAL_SHARDS="${LOCAL_DIR}/data/raw_shards"
  fi
fi
if [ -d "$LOCAL_SHARDS" ] && ls "$LOCAL_SHARDS"/*.gz >/dev/null 2>&1; then
  echo ">>> [1a] Đẩy $(ls "$LOCAL_SHARDS"/*.gz | wc -l) shard lên box (box sẽ bỏ qua cào)..."
  ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} "mkdir -p ${REMOTE_DIR}/data/raw_shards"
  rsync -azP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
    "$LOCAL_SHARDS"/ ${REMOTE}:${REMOTE_DIR}/data/raw_shards/
else
  echo "[!] [1a] Không thấy shard ở $LOCAL_SHARDS — box sẽ PHẢI tự cào (chậm). Đặt LOCAL_SHARDS=... nếu khác."
fi

# Khử lỗi đường dẫn + thiết bị + VLQA_DIR trong .env của box (DATA_STORAGE_ROOT dùng REMOTE_DIR,
# đúng cho cả user=root lẫn user thường; EMBED_DEVICE=cuda; VLQA_DIR trỏ thư mục tải VLQA bên dưới).
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} "sed -i 's|DATA_STORAGE_ROOT=.*|DATA_STORAGE_ROOT=${REMOTE_DIR}/data|g; s|VLQA_DIR=.*|VLQA_DIR=${REMOTE_DIR}/VLQA|g; s|EMBED_DEVICE=.*|EMBED_DEVICE=cuda|g; s|NEO4J_PASSWORD=.*|NEO4J_PASSWORD=vietlawbert2026|g; s|^BASE_MODEL_NAME=.*checkpoints.*|BASE_MODEL_NAME=BAAI/bge-m3|g; s|^EMBEDDING_MODEL_NAME=.*checkpoints.*|EMBEDDING_MODEL_NAME=BAAI/bge-m3|g' ${REMOTE_DIR}/.env 2>/dev/null || true"

# 1b. TẢI VLQA (eval) TỪ DRIVE — nguồn ngoài repo, không nằm trong rsync
echo ">>> [1b] Tải VLQA (train.json + legal_corpus.json) từ Drive về box..."
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} "cd ${REMOTE_DIR} && chmod +x scripts/fetch_vlqa.sh && VLQA_DIR=${REMOTE_DIR}/VLQA bash scripts/fetch_vlqa.sh"

# 1c. CÀI PHỤ THUỘC PYTHON (requirements) + TRÌNH DUYỆT PLAYWRIGHT (crawl dùng scrapy-playwright)
echo ">>> [1c] Cài requirements.txt + Playwright chromium trên box..."
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} bash -c "'
  cd ${REMOTE_DIR}
  pip install --break-system-packages -q -r requirements.txt
  if [ "$(id -u)" -eq 0 ] || sudo -n true 2>/dev/null; then
    python3 -m playwright install --with-deps chromium || python3 -m playwright install chromium
  else
    python3 -m playwright install chromium
  fi
  # torch phải chạy được KERNEL trên GPU (Blackwell/RTX 5080 cần cu128; torch cũ lỗi sm_120 dù is_available()=True)
  if ! python3 -c \"import torch; x=torch.randn(8,8).cuda(); (x@x).sum().item()\" 2>/dev/null; then
    echo \"    [!] torch chưa chạy kernel GPU -> cài lại bản cu128 (Blackwell)...\"
    pip install --break-system-packages -q --force-reinstall --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
  fi
'"

# 2. KIỂM TRA TRẠNG THÁI GPU
echo ">>> [2/5] Đang kiểm tra khả năng nhận diện GPU & PyTorch..."
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} bash -c "'
  export LD_LIBRARY_PATH=\$(python3 -c \"import nvidia.cudnn, nvidia.nccl, os; print(os.path.dirname(nvidia.cudnn.__file__) + \\\"/lib:\\\" + os.path.dirname(nvidia.nccl.__file__) + \\\"/lib\\\")\" 2>/dev/null):\$LD_LIBRARY_PATH
  python3 -c \"import torch; print(f\\\"✓ PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}\\\")\"
'"

# 3. KÍCH HOẠT TIẾN TRÌNH TRÊN CLOUD BẰNG TMUX
echo ">>> [3/5] Khởi động scripts/run_all_experiments.sh trong phiên tmux độc lập..."
ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} bash -c "'
  cd ${REMOTE_DIR}
  chmod +x scripts/run_all_experiments.sh
  rm -f MASTER_DONE.flag MASTER_FAILED.flag
  tmux kill-session -t master_exp 2>/dev/null || true
  mkdir -p outputs/logs/experiments

  # Tạo swapfile đệm 16GB trên SSD nếu máy <36GB RAM và chưa có swap (chống OOM trên máy 24-28GB RAM).
  RAM_GB=\$(awk '/MemTotal/ {printf \"%d\", \$2/1024/1024}' /proc/meminfo 2>/dev/null || echo 64)
  SWAP_MB=\$(awk '/SwapTotal/ {printf \"%d\", \$2/1024}' /proc/meminfo 2>/dev/null || echo 0)
  FREE_GB=\$(df -BG / | awk 'NR==2 {gsub(\"G\",\"\",\$4); print \$4}' 2>/dev/null || echo 0)
  if [ \"\$RAM_GB\" -lt 36 ] && [ \"\$SWAP_MB\" -lt 4096 ] && [ \"\$FREE_GB\" -ge 40 ]; then
    echo \"    [swap] RAM=\${RAM_GB}GB (<36GB) & ổ trống \${FREE_GB}GB -> tạo swapfile 16GB chống OOM...\"
    (fallocate -l 16G /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=16384 status=none) \
      && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile \
      && echo \"    ✓ Đã bật swap 16GB\" || echo \"    [!] Không bật được swap (có thể do container không có quyền CAP_SYS_ADMIN) — bỏ qua an toàn.\"
  fi

  # Tự tính dải nhân CPU an toàn (không lỗi taskset trên máy <16 nhân, tối đa 16 nhân để không chiếm hết máy chủ dùng chung).
  MAX_CPU=\$(( \$(nproc 2>/dev/null || echo 4) - 1 ))
  [ \"\$MAX_CPU\" -lt 0 ] && MAX_CPU=0
  [ \"\$MAX_CPU\" -gt 15 ] && MAX_CPU=15
  tmux new-session -d -s master_exp \"taskset -c 0-\${MAX_CPU} ./scripts/run_all_experiments.sh cuda > outputs/logs/experiments/master_orchestrator.log 2>&1 && touch MASTER_DONE.flag || touch MASTER_FAILED.flag\"
'"

# 4. GIÁM SÁT TIẾN TRÌNH THỰC THI THỜI GIAN THỰC
echo ">>> [4/5] Giám sát + KÉO KẾT QUẢ về local mỗi vòng (proof tăng dần, lỡ box chết vẫn còn số)..."
mkdir -p "${LOCAL_DIR}/outputs/benchmark/results" "${LOCAL_DIR}/outputs/logs/experiments"
while true; do
  STATUS=$(ssh -p ${CLOUD_PORT} -o ConnectTimeout=5 -o StrictHostKeyChecking=no ${REMOTE} bash -c "'
    if [ -f ${REMOTE_DIR}/MASTER_DONE.flag ]; then
      echo \"DONE\"
    elif [ -f ${REMOTE_DIR}/MASTER_FAILED.flag ]; then
      echo \"FAILED\"
    else
      echo \"RUNNING\"
    fi
  '" 2>/dev/null || echo "RETRY")

  if [ "$STATUS" == "DONE" ]; then
    echo ""
    echo "=================================================================="
    echo "✓ TOÀN BỘ CHU TRÌNH HUẤN LUYỆN & ĐỐI CHUẨN ĐÃ HOÀN TẤT THÀNH CÔNG!"
    echo "=================================================================="
    break
  elif [ "$STATUS" == "FAILED" ]; then
    echo "✗ Lỗi phát sinh trong quá trình chạy thực nghiệm trên Cloud!"
    scp -P ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE}:${REMOTE_DIR}/outputs/logs/experiments/master_orchestrator.log ./master_error.log 2>/dev/null || true
    if [ -f ./master_error.log ]; then
      tail -n 40 ./master_error.log
    fi
    exit 1
  else
    CURRENT_MODEL=$(ssh -p ${CLOUD_PORT} -o ConnectTimeout=5 -o StrictHostKeyChecking=no ${REMOTE} "grep -E 'TIẾN HÀNH CHO BACKBONE|GIAI ĐOẠN' ${REMOTE_DIR}/outputs/logs/experiments/master_orchestrator.log 2>/dev/null | tail -n 1" 2>/dev/null || true)
    LAST_LOG=$(ssh -p ${CLOUD_PORT} -o ConnectTimeout=5 -o StrictHostKeyChecking=no ${REMOTE} "tail -n 1 ${REMOTE_DIR}/outputs/logs/experiments/master_orchestrator.log 2>/dev/null" 2>/dev/null || true)
    echo "[$(date +'%H:%M:%S')] ${CURRENT_MODEL} | ${LAST_LOG}"
    # Kéo kết quả + log về local (chỉ file nhỏ: CSV/JSONL/log) — incremental, lỡ box chết vẫn giữ số đã ra.
    rsync -azq -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" ${REMOTE}:${REMOTE_DIR}/outputs/benchmark/results/ "${LOCAL_DIR}/outputs/benchmark/results/" 2>/dev/null || true
    rsync -azq -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" ${REMOTE}:${REMOTE_DIR}/outputs/logs/experiments/ "${LOCAL_DIR}/outputs/logs/experiments/" 2>/dev/null || true
    sleep 45
  fi
done

# 5. TẢI TOÀN BỘ THÀNH PHẨM VỀ MÁY LOCAL
echo ">>> [5/5] Bắt đầu tải toàn bộ thành phẩm thực nghiệm về máy trạm local..."

# 5.1 Tải toàn bộ bảng kết quả Benchmark (CSV: Master baseline, RQ1, RQ2, RQ3, RQ4)
mkdir -p "${LOCAL_DIR}/outputs/benchmark/results"
rsync -avzP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  ${REMOTE}:${REMOTE_DIR}/outputs/benchmark/results/ \
  "${LOCAL_DIR}/outputs/benchmark/results/"

# 5.2 Tải toàn bộ nhật ký thực nghiệm chi tiết
mkdir -p "${LOCAL_DIR}/outputs/logs/experiments"
rsync -avzP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  ${REMOTE}:${REMOTE_DIR}/outputs/logs/experiments/ \
  "${LOCAL_DIR}/outputs/logs/experiments/"

# 5.3 Tải mô hình cốt lõi phục vụ RAG (vietlawbert_mrl_final)
mkdir -p "${LOCAL_DIR}/outputs/models/vietlawbert_mrl_final"
rsync -avzP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  ${REMOTE}:${REMOTE_DIR}/outputs/models/vietlawbert_mrl_final/ \
  "${LOCAL_DIR}/outputs/models/vietlawbert_mrl_final/"

# 5.4 Tải toàn bộ tập kiểm chuẩn Ground-Truth và tập Triplets đã sinh
mkdir -p "${LOCAL_DIR}/outputs/benchmark" "${LOCAL_DIR}/outputs/artifacts/triplets"
rsync -avzP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  --include "*.jsonl" --exclude "*" \
  ${REMOTE}:${REMOTE_DIR}/outputs/benchmark/ \
  "${LOCAL_DIR}/outputs/benchmark/" || true

rsync -avzP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  ${REMOTE}:${REMOTE_DIR}/outputs/artifacts/triplets/ \
  "${LOCAL_DIR}/outputs/artifacts/triplets/" || true

# 5.5 Tải các checkpoints mô hình đã huấn luyện
mkdir -p "${LOCAL_DIR}/outputs/checkpoints"
rsync -avzP -e "ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no" \
  ${REMOTE}:${REMOTE_DIR}/outputs/checkpoints/ \
  "${LOCAL_DIR}/outputs/checkpoints/" || true

echo "=================================================================="
echo "✓ TOÀN BỘ THÀNH PHẨM ĐÃ ĐƯỢC ĐỒNG BỘ VỀ MÁY CỦA BẠN:"
echo "  1. Bảng đối đầu 7 mô hình  : ${LOCAL_DIR}/outputs/benchmark/results/master_baseline_comparison.csv"
echo "  2. Bảng thực nghiệm RQ1-RQ4 : ${LOCAL_DIR}/outputs/benchmark/results/rq*.csv"
echo "  3. Trọng số mô hình RAG     : ${LOCAL_DIR}/outputs/models/vietlawbert_mrl_final/"
echo "  4. Tập kiểm chuẩn chuẩn hóa: ${LOCAL_DIR}/outputs/benchmark/"
echo "=================================================================="

# BỔ SUNG: Không tự động tắt máy nếu bạn đang muốn tận dụng CPU làm việc khác
echo "=================================================================="
echo "✓ THÀNH PHẨM ĐÃ TẢI XONG VỀ MÁY DELL G7!"
echo "⚠  MÁY ẢO VẪN ĐANG MỞ để bạn tiếp tục chạy các tác vụ CPU."
echo "   Khi hoàn tất mọi việc, hãy vào Dashboard nhà cung cấp để Xóa Container ngừng tính cước."
echo "=================================================================="
# (Nếu sau này muốn tự tắt máy thì chỉ cần bỏ dấu # ở dòng dưới)
# ssh -p ${CLOUD_PORT} -o StrictHostKeyChecking=no ${REMOTE} "poweroff 2>/dev/null || true"
echo -e "\a"