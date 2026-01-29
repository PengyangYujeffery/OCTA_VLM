#!/bin/bash
# ============================================================================
# OCTA-VLM 完整评估脚本 - 所有模型 × 所有测试集
# ============================================================================

set -e

# ============================================================================
# 路径配置
# ============================================================================

# 模型
MODEL_MIXED="/home/jovyan/work/outputs/octa_vlm/exp_v5_weighted/checkpoint_best"
MODEL_6MM="/home/jovyan/work/outputs/octa_vlm/cross_protocol_experiments/exp_A_6mm_to_6mm/checkpoint_best"
MODEL_3MM="/home/jovyan/work/outputs/octa_vlm/cross_protocol_experiments/exp_C_3mm_to_3mm/checkpoint_best"

# 测试数据
INDEPENDENT_TEST="/home/jovyan/work/octa_vlm/octa_vlm_v2/redesign_v1/independent_test_set/test_set_full.json"
TEST_6MM="/home/jovyan/work/outputs/octa_vlm/cross_protocol_qa/6mm/test.json"
TEST_3MM="/home/jovyan/work/outputs/octa_vlm/cross_protocol_qa/3mm/test.json"
TEST_CROSS_3MM="/home/jovyan/work/outputs/octa_vlm/cross_protocol_qa/6mm/test_cross_3mm.json"
TEST_CROSS_6MM="/home/jovyan/work/outputs/octa_vlm/cross_protocol_qa/3mm/test_cross_6mm.json"

# 图像目录
IMG_6MM="/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)"
IMG_3MM="/home/jovyan/work/Datasets/OCTA500_data/OCTA_3mm/Projection Maps/OCTA(ILM_OPL)"

# 评估脚本
EVAL_SCRIPT="/home/jovyan/work/evaluate_octa_vlm.py"

# 输出目录
OUTPUT_BASE="/home/jovyan/work/outputs/octa_vlm/eval_results"

# ============================================================================
# 开始
# ============================================================================
mkdir -p "$OUTPUT_BASE"

echo "============================================================================"
echo "OCTA-VLM 完整评估 - $(date)"
echo "============================================================================"
echo ""
echo "将评估以下组合："
echo "  1. 混合模型 → 独立测试集 (验证模板记忆)"
echo "  2. 6mm模型 → 6mm测试 (Exp-A 基准)"
echo "  3. 6mm模型 → 3mm测试 (Exp-B 跨协议)"
echo "  4. 3mm模型 → 3mm测试 (Exp-C 基准)"
echo "  5. 3mm模型 → 6mm测试 (Exp-D 跨协议)"
echo "  6. 混合模型 → 6mm测试 (对照)"
echo "  7. 混合模型 → 3mm测试 (对照)"
echo ""

# ============================================================================
# 评估1: 混合模型 → 独立测试集 ⭐ 最重要
# ============================================================================
echo ">>> [1/7] 混合模型 → 独立测试集 (验证模板记忆)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_MIXED" \
    --test_data "$INDEPENDENT_TEST" \
    --image_dir "$IMG_6MM" \
    --output_dir "${OUTPUT_BASE}/1_mixed_independent"

# ============================================================================
# 评估2: Exp-A (6mm→6mm)
# ============================================================================
echo ""
echo ">>> [2/7] Exp-A: 6mm模型 → 6mm测试 (基准)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_6MM" \
    --test_data "$TEST_6MM" \
    --image_dir "$IMG_6MM" \
    --output_dir "${OUTPUT_BASE}/2_exp_A_6mm_to_6mm"

# ============================================================================
# 评估3: Exp-B (6mm→3mm)
# ============================================================================
echo ""
echo ">>> [3/7] Exp-B: 6mm模型 → 3mm测试 (跨协议)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_6MM" \
    --test_data "$TEST_CROSS_3MM" \
    --image_dir "$IMG_3MM" \
    --output_dir "${OUTPUT_BASE}/3_exp_B_6mm_to_3mm"

# ============================================================================
# 评估4: Exp-C (3mm→3mm)
# ============================================================================
echo ""
echo ">>> [4/7] Exp-C: 3mm模型 → 3mm测试 (基准)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_3MM" \
    --test_data "$TEST_3MM" \
    --image_dir "$IMG_3MM" \
    --output_dir "${OUTPUT_BASE}/4_exp_C_3mm_to_3mm"

# ============================================================================
# 评估5: Exp-D (3mm→6mm)
# ============================================================================
echo ""
echo ">>> [5/7] Exp-D: 3mm模型 → 6mm测试 (跨协议)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_3MM" \
    --test_data "$TEST_CROSS_6MM" \
    --image_dir "$IMG_6MM" \
    --output_dir "${OUTPUT_BASE}/5_exp_D_3mm_to_6mm"

# ============================================================================
# 评估6: 混合模型 → 6mm测试 (对照)
# ============================================================================
echo ""
echo ">>> [6/7] 混合模型 → 6mm测试 (对照)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_MIXED" \
    --test_data "$TEST_6MM" \
    --image_dir "$IMG_6MM" \
    --output_dir "${OUTPUT_BASE}/6_mixed_6mm"

# ============================================================================
# 评估7: 混合模型 → 3mm测试 (对照)
# ============================================================================
echo ""
echo ">>> [7/7] 混合模型 → 3mm测试 (对照)"
python "$EVAL_SCRIPT" \
    --checkpoint "$MODEL_MIXED" \
    --test_data "$TEST_3MM" \
    --image_dir "$IMG_3MM" \
    --output_dir "${OUTPUT_BASE}/7_mixed_3mm"

# ============================================================================
# 汇总结果
# ============================================================================
echo ""
echo "============================================================================"
echo "所有评估完成! - $(date)"
echo "============================================================================"
echo ""
echo "结果目录: ${OUTPUT_BASE}/"
echo ""
ls -la "${OUTPUT_BASE}/"

# 提取关键指标
echo ""
echo "============================================================================"
echo "关键指标汇总"
echo "============================================================================"
echo ""

for dir in "${OUTPUT_BASE}"/*/; do
    name=$(basename "$dir")
    json_file=$(ls "$dir"/*.json 2>/dev/null | head -1)
    if [ -f "$json_file" ]; then
        refusal=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['summary']['refusal_rate']*100:.1f}%\")" 2>/dev/null || echo "N/A")
        echo "  $name: Refusal Rate = $refusal"
    fi
done

echo ""
echo "详细结果请查看各目录下的JSON文件"
