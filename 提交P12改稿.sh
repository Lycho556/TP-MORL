#!/bin/sh
# 在 Mac 终端里运行：cd ~/Desktop/TP-MORL && sh 提交P12改稿.sh
# 提交 P12 改稿用到的脚本、结果和图，然后推送。论文 tex 不在仓库里（.gitignore），不受影响。
set -e
# 我这边的虚拟机没有删除权限，检查时留下了 git 的锁文件；Mac 上没有其他 git 在运行时可以直接删掉
rm -f .git/index.lock
git add .gitignore scripts/audit_manuscript_numbers.py scripts/audit_manuscript_numbers_equalvalue.py \
  scripts/p12_learned_indicators.py scripts/p5_spatial_ext.py scripts/p12_figdata.py scripts/p12_fill_ablation.py \
  scripts/p12_fill_supp.py scripts/p12_fill_tex.py scripts/p12_numbers.py scripts/p12_robust_numbers.py \
  scripts/p12_supp_tables.py scripts/p12_tables.py \
  results_p12_paper/*.csv results_p12_paper/*.json results_p12_paper/*.tex results_p12_paper/figdata \
  results_p12_paper/local_rules results_p12_paper/rules_local results_p12_paper/tex \
  paper_ijgis/figsrc/fig4_study_area.py paper_ijgis/figsrc/fig5_ladder.py paper_ijgis/figsrc/fig5_schedules.py \
  paper_ijgis/figsrc/fig6_learning.py paper_ijgis/figsrc/fig7_timing_corridors.py \
  paper_ijgis/figsrc/fig1_framework.py paper_ijgis/figsrc/figA1_construction.py \
  paper_ijgis/figures/fig4_study_area.* paper_ijgis/figures/fig5_ladder.* paper_ijgis/figures/fig5_schedules.* \
  paper_ijgis/figures/fig6_learning.* paper_ijgis/figures/fig7_timing_corridors.* \
  paper_ijgis/figures/fig1_framework.* paper_ijgis/figures/figA1_construction.* 提交P12改稿.sh
git -c user.name=Lycho -c user.email=user@Lycho.local commit -m "[p12] paper numbers, supplementary tables, and figures under the balanced valuation

- p12_learned_indicators: random seeds, best-year hit, seed parse fix
- p5_spatial_ext: spill_bonus called without EV (EV was passed as delta)
- p12_numbers / p12_tables / p12_fill_tex / p12_robust_numbers: main-text tables and numbers
- p12_supp_tables / p12_fill_supp / p12_fill_ablation: supplementary tables and text from P12 results
- p12_figdata + figsrc: Figures 4-7 redrawn (target uses, ladder with learned and best year first, learning on test draws);
  Figure 1 names the learned value correction; Figure A1 shows the balanced value and the current equation numbers
- audit_manuscript_numbers: new audit (tables verbatim, numbers traceable, carried-over sentences listed);
  the equal-value audit kept as audit_manuscript_numbers_equalvalue.py"
git push
