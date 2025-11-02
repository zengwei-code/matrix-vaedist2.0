#!/bin/bash

################################################################################
# Matrix VAE Distillation 多机训练统一启动脚本 - 适配商用平台（Kubernetes等）
# 
# 使用场景：
#   - 商用容器平台自动在每个节点执行此脚本
#   - 平台通过环境变量提供分布式配置
#   - 不需要手动在每个节点单独启动
#
# 平台环境变量（可选，有默认值）：
#   - WORLD_SIZE: 节点总数（默认1，单节点模式）
#   - RANK: 当前节点编号（默认0，单节点模式）
#   - MASTER_ADDR: Master节点地址（默认自动检测）
#   - MASTER_PORT: Master端口（默认29500）
#
# 特性：
#   1. 默认值支持：无需设置环境变量即可运行（单节点模式）
#   2. 环境变量覆盖：支持通过环境变量自定义配置（多节点模式）
#   3. 自动检测：自动检测节点信息和网络配置
################################################################################

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo ""
    echo "=========================================="
    echo "$1"
    echo "=========================================="
}

################################################################################
# 1. 分布式环境配置（智能默认值 + 环境变量覆盖）
################################################################################

print_header "Matrix VAE Distillation 多机训练环境初始化"

# 获取每个节点的 GPU 数量
GPUS_PER_NODE=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
print_info "检测到每个节点有 ${GPUS_PER_NODE} 个GPU"

# ========== 关键：智能默认值 + 环境变量覆盖 ==========
# 方案：如果环境变量不存在，使用默认值（单节点模式）
# 如果环境变量存在，使用环境变量的值（多节点模式）

# WORLD_SIZE: 节点总数（默认1，单节点模式）
NNODES=${WORLD_SIZE:-1}

# RANK: 当前节点编号（默认0，单节点模式）
# 注意：多节点时必须通过环境变量设置，每个节点不同的值
NODE_RANK=${RANK:-0}

# MASTER_ADDR: Master节点地址
# 默认值1：尝试从环境变量获取主机名/IP
# 默认值2：如果还是空，尝试自动检测（当前主机）
if [ -z "$MASTER_ADDR" ]; then
    # 尝试从常见的平台环境变量获取
    if [ ! -z "$SLURM_NODELIST" ]; then
        # SLURM 平台：从 SLURM_NODELIST 提取第一个节点
        MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -1)
        print_info "从 SLURM_NODELIST 检测到 Master: $MASTER_ADDR"
    elif [ ! -z "$HOSTNAME" ]; then
        # 使用当前主机名（仅单节点模式）
        if [ "$NNODES" -eq 1 ]; then
            MASTER_ADDR="127.0.0.1"
        else
            MASTER_ADDR=$(hostname -I | awk '{print $1}')
            print_warning "多节点模式但 MASTER_ADDR 未设置，使用当前主机IP: $MASTER_ADDR"
            print_warning "请确保这是 Master 节点的IP地址！"
        fi
    else
        MASTER_ADDR="127.0.0.1"
    fi
fi

# MASTER_PORT: Master端口（默认29500，通常不需要修改）
MASTER_PORT=${MASTER_PORT:-29500}

# 计算总进程数
TOTAL_PROCESSES=$((NNODES * GPUS_PER_NODE))

# ========== 智能模式检测 ==========
if [ "$NNODES" -eq 1 ]; then
    print_info "模式: 单节点训练（自动模式）"
    print_info "提示: 如需多节点，请设置 WORLD_SIZE 和 RANK 环境变量"
elif [ "$NNODES" -gt 1 ]; then
    print_info "模式: 多节点训练"
    # 多节点模式下的校验
    if [ "$NODE_RANK" -ge "$NNODES" ]; then
        print_error "RANK ($NODE_RANK) 必须小于 WORLD_SIZE ($NNODES)"
        exit 1
    fi
    
    if [ "$NODE_RANK" -eq 0 ]; then
        print_info "角色: Master 节点"
    else
        print_info "角色: Worker 节点"
    fi
else
    print_error "无效的 WORLD_SIZE: $NNODES"
    exit 1
fi

print_info "节点总数: $NNODES"
print_info "当前节点: $NODE_RANK"
print_info "Master地址: $MASTER_ADDR:$MASTER_PORT"
print_info "每节点GPU: $GPUS_PER_NODE"
print_info "总进程数: $TOTAL_PROCESSES"

# 导出环境变量（供后续使用）
export WORLD_SIZE=$NNODES
export RANK=$NODE_RANK
export MASTER_ADDR=$MASTER_ADDR
export MASTER_PORT=$MASTER_PORT

# 设置CUDA可见设备（使用当前节点的所有GPU）
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# ========== 项目特定的环境变量 ==========
# 🔧 强制使用本地模型（设置环境变量）
export TORCH_HOME="./models_cache"
export HF_HOME="./models_cache"
export HF_HUB_OFFLINE=1  # 强制离线模式

# 解决显存碎片化问题
export PYTORCH_ALLOC_CONF=expandable_segments:True

################################################################################
# 2. NCCL优化配置
################################################################################

print_header "配置NCCL通信"

# NCCL基础配置
export NCCL_DEBUG=${NCCL_DEBUG:-"WARN"}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-"eth0"}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-"eth0"}
export NCCL_ALGO=${NCCL_ALGO:-"Ring"}

# 如果有InfiniBand，配置IB
if [ ! -z "$NCCL_IB_HCA" ]; then
    print_info "检测到InfiniBand配置: $NCCL_IB_HCA"
    export NCCL_IB_DISABLE=0
else
    export NCCL_IB_DISABLE=1
    print_warning "未配置InfiniBand，使用以太网"
fi

# H100优化的NCCL配置
export NCCL_P2P_DISABLE=0

# 根据节点数调整NCCL超时（节点越多，超时越长）
if [ "$NNODES" -ge 8 ]; then
    export NCCL_TIMEOUT=14400                 # 8+节点：4小时超时
    export NCCL_BUFFSIZE=33554432             # 32MB大缓冲区
    export NCCL_NSOCKS_PERTHREAD=8            # 更多socket
    print_info "使用大规模多机配置（8+节点）"
elif [ "$NNODES" -ge 4 ]; then
    export NCCL_TIMEOUT=10800                 # 4节点：3小时超时
    export NCCL_BUFFSIZE=25165824             # 24MB缓冲区
    export NCCL_NSOCKS_PERTHREAD=6            # 适中socket
    print_info "使用中大规模多机配置（4节点，32卡）"
elif [ "$NNODES" -ge 2 ]; then
    export NCCL_TIMEOUT=7200                  # 2-3节点：2小时超时
    export NCCL_BUFFSIZE=16777216             # 16MB缓冲区
    export NCCL_NSOCKS_PERTHREAD=4
    print_info "使用中等规模多机配置（2-3节点）"
else
    export NCCL_TIMEOUT=3600                  # 单节点：1小时超时
    export NCCL_BUFFSIZE=16777216             # 16MB缓冲区
    export NCCL_NSOCKS_PERTHREAD=4
fi

export NCCL_SOCKET_NTHREADS=8
export NCCL_NET_GDR_LEVEL=5

# PyTorch分布式配置
export TORCH_DISTRIBUTED_TIMEOUT=${TORCH_DISTRIBUTED_TIMEOUT:-27200}
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ENABLE_MONITORING=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1  # 启用异步错误处理

print_success "NCCL配置完成"

################################################################################
# 3. CUDA和PyTorch优化
################################################################################

print_header "配置CUDA优化"

# H100专用配置
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
export TORCH_CUDA_ARCH_LIST="9.0"
export CUDA_LAUNCH_BLOCKING=0

# H100性能优化
export TORCH_CUDNN_V8_API_ENABLED=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

# 过滤警告
export PYTHONWARNINGS="ignore::UserWarning"

# 设置OMP线程数
export OMP_NUM_THREADS=1

print_success "CUDA优化配置完成"

################################################################################
# 4. Conda环境激活
################################################################################

print_header "激活Conda环境"

# 初始化conda（如果需要）
if [ -f "/mnt/project_modelware/zhaojian/miniconda3/etc/profile.d/conda.sh" ]; then
    source /mnt/project_modelware/zhaojian/miniconda3/etc/profile.d/conda.sh
    print_success "Conda已初始化"
else
    print_warning "Conda初始化脚本未找到，跳过"
fi

# 激活环境（根据你的实际环境名称修改）
if command -v conda &> /dev/null; then
    conda activate tiny-vae
    print_success "已激活conda环境: tiny-vae"
fi

################################################################################
# 5. 检查训练环境
################################################################################

print_header "验证训练环境"

# 检查Python环境
if python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'支持bf16: {torch.cuda.is_bf16_supported()}')" 2>/dev/null; then
    print_success "Python环境检查通过"
else
    print_error "Python环境检查失败"
    exit 1
fi

# 检查GPU
if nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    print_success "GPU: $GPU_NAME (${GPU_MEMORY}MB)"
else
    print_error "未检测到GPU"
    exit 1
fi

# 检查数据目录
CACHE_ROOT="Dataset/distill_cache"
if [ ! -d "$CACHE_ROOT/train" ]; then
    print_error "数据缓存目录不存在: $CACHE_ROOT/train"
    print_error "请先运行 scripts/run_cache.sh 生成缓存"
    exit 1
fi

print_success "数据目录检查通过"

################################################################################
# 6. 配置训练参数
################################################################################

print_header "配置训练参数"

# 训练参数配置（与 run_train.sh 保持一致）
CACHE_ROOT="Dataset/distill_cache"
OUTPUT_DIR="outputs/$(date +%Y%m%d_%H%M%S)"
BATCH_SIZE=4              # 每个GPU的batch size
NUM_WORKERS=4
LR=1e-4
MAX_STEPS=50000

# 损失权重配置
RECONSTRUCTION_WEIGHT=1.0
PERCEPTUAL_WEIGHT=1.0
KL_WEIGHT=1e-6
LATENT_WEIGHT=0.5
PROJ_COEF=0.5
DISCRIMINATOR_WEIGHT=0.1
DISCRIMINATOR_START=5000
DISCRIMINATOR_FACTOR=1.0

# 训练配置
LOG_INTERVAL=50
SAVE_INTERVAL=5000
MIXED_PRECISION="fp16"
GRADIENT_CLIP=1.0
EMA_DECAY=0.9999
SEED=42

# 计算总batch size
TOTAL_BATCH_SIZE=$((BATCH_SIZE * TOTAL_PROCESSES))

print_info "训练参数："
print_info "  - 缓存目录: $CACHE_ROOT"
print_info "  - 输出目录: $OUTPUT_DIR"
print_info "  - 每个GPU batch size: $BATCH_SIZE"
print_info "  - 总batch size: $TOTAL_BATCH_SIZE (${BATCH_SIZE} × ${TOTAL_PROCESSES})"
print_info "  - 学习率: $LR"
print_info "  - 最大步数: $MAX_STEPS"
print_info "  - 混合精度: $MIXED_PRECISION"

# 创建输出目录
mkdir -p $OUTPUT_DIR

################################################################################
# 7. 显示启动信息
################################################################################

print_header "启动信息总览"

cat << EOF
节点信息:
  - 总节点数: $NNODES
  - 当前节点: $NODE_RANK
  - 每节点GPU: $GPUS_PER_NODE
  - 总GPU数: $TOTAL_PROCESSES

网络配置:
  - Master地址: $MASTER_ADDR
  - Master端口: $MASTER_PORT
  - 网络接口: $NCCL_SOCKET_IFNAME

训练配置:
  - 输出目录: $OUTPUT_DIR
  - 每个GPU batch size: $BATCH_SIZE
  - 总batch size: $TOTAL_BATCH_SIZE
  - 学习率: $LR
  - 最大步数: $MAX_STEPS
  - 混合精度: $MIXED_PRECISION

环境优化:
  - NCCL超时: ${NCCL_TIMEOUT}s
  - PyTorch超时: ${TORCH_DISTRIBUTED_TIMEOUT}s
  - InfiniBand: $([ "$NCCL_IB_DISABLE" -eq 0 ] && echo "启用" || echo "禁用")
EOF

################################################################################
# 8. 启动训练（所有节点都启动，由 accelerate 协调）
################################################################################

print_header "启动训练进程"

if [ "$NODE_RANK" -eq 0 ]; then
    print_success "当前是Master节点 (Rank 0)，启动训练..."
else
    print_info "当前是Worker节点 (Rank $NODE_RANK)，启动训练进程..."
fi

# 所有节点都启动 accelerate，但 accelerate 会根据 NODE_RANK 自动协调
accelerate launch \
    --main_process_ip $MASTER_ADDR \
    --main_process_port $MASTER_PORT \
    --machine_rank $NODE_RANK \
    --num_machines $NNODES \
    --num_processes $TOTAL_PROCESSES \
    --mixed_precision $MIXED_PRECISION \
    train.py \
    --cache_root $CACHE_ROOT \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --num_workers $NUM_WORKERS \
    --lr $LR \
    --max_steps $MAX_STEPS \
    --gradient_clip $GRADIENT_CLIP \
    --ema_decay $EMA_DECAY \
    --seed $SEED \
    --reconstruction_weight $RECONSTRUCTION_WEIGHT \
    --perceptual_weight $PERCEPTUAL_WEIGHT \
    --kl_weight $KL_WEIGHT \
    --latent_weight $LATENT_WEIGHT \
    --proj_coef $PROJ_COEF \
    --discriminator_weight $DISCRIMINATOR_WEIGHT \
    --discriminator_start $DISCRIMINATOR_START \
    --discriminator_factor $DISCRIMINATOR_FACTOR \
    --log_interval $LOG_INTERVAL \
    --save_interval $SAVE_INTERVAL \
    --mixed_precision $MIXED_PRECISION

TRAIN_EXIT_CODE=$?

print_header "训练完成"

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    print_success "训练成功完成"
else
    print_error "训练异常退出 (退出码: $TRAIN_EXIT_CODE)"
fi

# 显示输出目录（仅Master节点）
if [ "$NODE_RANK" -eq 0 ]; then
    print_success "训练结果: $OUTPUT_DIR"
    print_info "TensorBoard日志: $OUTPUT_DIR/tensorboard"
    print_info "Checkpoints: $OUTPUT_DIR/checkpoints"
fi

exit $TRAIN_EXIT_CODE

