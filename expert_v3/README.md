# 当前动作专家

T、S、A、R 运行同一套控制策略，各自提供物理环境、接触点和响应模型。

- task_manager.py 管理旋转、平移、位置恢复和任务终止。
- unified_rotation.py 执行接触，rotation_lookahead.py 对当前推动和下一次换点进行预测。
- translation_task.py 执行平移；contact_selection.py 在需要时使用四接触前瞻，在位置误差小于 5 毫米且角度误差小于 5° 时选择末端微调。
- run_expert.py 运行单场，benchmark_full.py 运行固定场景并在新环境中复播成功示范。

[逐场成绩](results/guarded_contact_fixes_208/comparison.csv) · [场景和预算](results/guarded_contact_fixes_208/manifest.json) · [运行命令](../README.md)
