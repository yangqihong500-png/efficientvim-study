# 团队协作指南（两人小组）

本项目遵循《人工智能》课程期末项目 Python 与 GitHub 工程代码规范。

## 1. 分支策略
- `main`：始终保持稳定、可运行、CI 全绿。**禁止直接在 `main` 上堆叠开发提交。**
- 新功能：`feature/<issue编号>-<简短英文描述>`，例如 `feature/1-unified-trainer`
- 缺陷修复：`fix/<issue编号>-<简短英文描述>`，例如 `fix/5-cifar-split-seed`
- 文档更新：`docs/<主题>`，例如 `docs/experiment-plan`
- 实验配置与分析：`experiment/<主题>`，例如 `experiment/hsm-ablation`

## 2. 提交信息规范（Conventional Commits）
统一格式：`type(scope): summary`，例如：
- `feat(model): add course-scale EfficientViM with CIFAR stem`
- `feat(train): add unified trainer with AMP and KD support`
- `test(model): cover HSM ablation variants and gradient flow`
- `docs(plan): add one-page proposal and role allocation`
- `ci: configure ruff and pytest workflow`

禁止使用 `update`、`修改一下`、`final` 等无意义提交信息。

## 3. 提交前本地必跑检查
```bash
ruff format .
ruff check .
pytest -q
```

## 4. Pull Request 协作流程
1. 在 GitHub 上创建或认领 Issue，明确验收条件与负责人。
2. 从最新 `main` 切出短分支开发。
3. 推送分支并创建 PR，填写 `.github/PULL_REQUEST_TEMPLATE.md` 并关联 `Closes #编号`。
4. 确认 GitHub Actions `ci` 为绿色，由另一位组员完成 Code Review 后采用 **Squash merge** 合并并删除分支。
