#!/bin/bash
# ============================================================================
# 快速路径查找脚本
# 运行此脚本找到所有需要的文件位置
# ============================================================================

echo "============================================================================"
echo "OCTA-VLM 路径查找"
echo "============================================================================"

WORK_DIR="/home/jovyan/work"

echo ""
echo "1. 查找 exp_v5_weighted (原始最佳模型):"
find "$WORK_DIR" -type d -name "exp_v5_weighted" 2>/dev/null | while read p; do
    echo "   $p"
done

echo ""
echo "2. 查找 independent_test_set:"
find "$WORK_DIR" -type d -name "independent_test_set" 2>/dev/null | while read p; do
    echo "   $p"
    ls "$p"/*.json 2>/dev/null | head -3 | sed 's/^/      /'
done

echo ""
echo "3. 查找 test_set_full.json:"
find "$WORK_DIR" -name "test_set_full.json" 2>/dev/null | while read p; do
    echo "   $p"
done

echo ""
echo "4. 查找 cross_protocol_qa:"
find "$WORK_DIR" -type d -name "cross_protocol_qa" 2>/dev/null | while read p; do
    echo "   $p"
done

echo ""
echo "5. 查找 cross_protocol_experiments:"
find "$WORK_DIR" -type d -name "cross_protocol_experiments" 2>/dev/null | while read p; do
    echo "   $p"
    ls "$p" 2>/dev/null | head -5 | sed 's/^/      /'
done

echo ""
echo "6. 查找 evaluate_independent_test.py:"
find "$WORK_DIR" -name "evaluate_independent_test.py" 2>/dev/null | while read p; do
    echo "   $p"
done

echo ""
echo "7. 检查OCTA图像目录:"
for subset in "OCTA_6mm" "OCTA_3mm"; do
    path="${WORK_DIR}/Datasets/OCTA500_data/${subset}/Projection Maps/OCTA(ILM_OPL)"
    if [ -d "$path" ]; then
        count=$(ls "$path"/*.bmp 2>/dev/null | wc -l)
        echo "   ✓ $path (${count} images)"
    else
        echo "   ✗ $path (不存在)"
    fi
done

echo ""
echo "============================================================================"
echo "请根据以上输出修改 run_evaluations.sh 中的路径配置"
echo "============================================================================"
