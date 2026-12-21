# GitHub 协作、PR 合并与 Mac↔Windows 双机同步速查手册（SOP）

> 每次开发新功能、修 Bug、加实验或更新文档，都完全复用这一套固定流程。收藏本页即可，两人小组通用。

---

## 一、看懂两个终端窗口（防贴错命令）

| 窗口行首提示符 | 代表哪台电脑 | 用来做什么 |
| :--- | :--- | :--- |
| `octave@octavedeMacBook ... %` | **Mac 本地** | 写代码、跑 `ruff`/`pytest`、Git 提交推送、画图写论文 |
| `lenovo@LAPTOP-I2TCFNV7 D:\...>` | **Windows GPU 机** | 专门用 RTX 4050 跑训练、评估、测延迟/吞吐 |

连接 Windows 的固定命令（Mac 终端运行）：
```bash
ssh -t lenovo@100.86.153.122 'cd /d D:\dl-efficientvim\efficientvim-study && cmd'
```

---

## 二、每次改代码的固定 6 步 PR 闭环

### 第 1 步：GitHub 网页建 Issue（记下编号 `#N`）
打开 `https://github.com/yangqihong500-png/efficientvim-study/issues` → 点 **New issue**：
- 选 **Assignees**（负责人）和 **Labels**（`feature` / `bug` / `docs` / `experiment` / `priority-high`）
- 正文写清 4 项：**背景、目标、验收条件、截止时间** → 点 **Create**，记下编号（如 `#5`）。

---

### 第 2 步：确保在最新 `main`，切出短分支（禁止直接在 `main` 提交！）

**命令行版（Mac 终端）**：
```bash
cd ~/Documents/Antigravity/efficientvim-study
git checkout main
git pull origin main
git checkout -b feature/<编号>-<英文简述>
```
**VS Code 图形版**：
- 左下角切到 `main` → 点同步按钮拉取最新代码；
- 再点左下角 `main` → **创建新分支（Create new branch）** → 输入分支名回车。

**分支命名前缀速查**：
| 前缀 | 用途 | 示例 |
| :--- | :--- | :--- |
| `feature/` | 新增功能 | `feature/5-summary-script` |
| `fix/` | 修复缺陷 | `fix/6-oom-batch-size` |
| `perf/` | 性能优化 | `perf/2-dataloader-speedup` |
| `docs/` | 更新文档/实验总账 | `docs/7-update-baseline-log` |
| `experiment/` | 实验配置/消融调整 | `experiment/8-kd-tuning` |

---

### 第 3 步：提交前必跑本地质量门禁（确保推送后 CI 一次变绿）

在 Mac 终端（或 VS Code 底部终端 `Ctrl + \``）运行：
```bash
source .venv/bin/activate
ruff format .
ruff check .
ruff format --check .
pytest -q
```
> 全部通过再提交！如果 `pytest` 偶发报 `No module named 'efficientvim_study'`（iCloud 隐藏了 `.pth`），跑一行即可恢复：
> ```bash
> chflags nohidden .venv/lib/python3.11/site-packages/_editable_impl_efficientvim_study.pth
> ```

---

### 第 4 步：按规范格式提交并推送分支

**提交信息固定格式**：`type(scope): 简短说明结果`

| type | 含义 | 示例 |
| :--- | :--- | :--- |
| `feat` | 新功能 | `feat(scripts): add result summary and Pareto plot script` |
| `fix` | 修 Bug | `fix(train): handle empty cache on resume` |
| `perf` | 性能优化 | `perf(data): enable persistent_workers` |
| `docs` | 文档/实验记录 | `docs(experiments): record ResNet-18 3-seed baseline results` |
| `test` | 补测试 | `test(metrics): cover per-class accuracy edge cases` |
| `refactor` | 重构 | `refactor(models): clean up stem factory` |
| `ci` | CI 流程 | `ci: cache pip wheels` |

**VS Code 图形版**：
- 确认输入框上方显示 **`在"<你的新分支>"提交`**（绝不能是 `main`！）；
- 填入提交信息 → 点 **✓ 提交** → 点 **发布分支（Publish Branch）**。

**命令行版**：
```bash
git add .
git commit -m "feat(scope): 你的提交说明"
git push -u origin HEAD
```

---

### 第 5 步：GitHub 网页提 PR → CI 绿灯 → Squash Merge

1. 打开仓库网页，点顶部绿色按钮 **Compare & pull request**。
2. 标题用与提交一致的清晰描述；正文在 `## 关联任务` 下填写 **`Closes #<Issue编号>`**，勾选验证项 → 点 **Create pull request**。
3. *(两人协作加分项)*：请另一位组员点进 **Files changed → Review changes → Approve** 留一句简短审查意见。
4. 等下方 **`ci` 变成绿色对勾 ✅** 后：
   - 点 **Squash and merge**（若下拉默认是 Merge pull request，点旁边小三角选 **Squash and merge**）；
   - 合并后点 **Delete branch** 删除远程旧分支。

---

### 第 6 步：切回 `main`、拉取合并结果、清掉本地旧分支（每次合并后必做！）

```bash
cd ~/Documents/Antigravity/efficientvim-study
git checkout main
git pull origin main
git branch -d <刚合并的旧分支名>
```
> **看懂 VS Code Git 图口诀**：合并后远程 **`☁ origin/main`** 往前走了一格，本地靶心 **`◎`** 必须也跟着移到 `main` 上，下次开新分支才不会基于旧代码。

---

## 三、Mac ↔ Windows RTX 4050 双机同步固定命令（均在 **Mac 终端 `%`** 运行）

### 1. 代码同步：Mac → Windows（每次合完 PR 要去 Windows 跑实验前运行）
只同步代码、配置、文档和 `.git`，**绝对不会碰 Windows 里的 `data/`、`.venv/` 和 `results/`**：
```bash
tar -czf - -C ~/Documents/Antigravity/efficientvim-study .git src scripts configs docs | ssh lenovo@100.86.153.122 "tar -xzf - -C D:/dl-efficientvim/efficientvim-study"
```

### 2. 结果回传：Windows → Mac（跑完实验后把 JSON / CSV / 日志拉回 Mac 汇总画图）
自动跳过几十 MB 的 `.pt` 权重文件，只回传轻量级的指标、曲线 CSV、逐样本预测和混淆矩阵（几秒传完）：
```bash
mkdir -p ~/Documents/Antigravity/efficientvim-study/results
ssh lenovo@100.86.153.122 "tar --exclude=*.pt --exclude=*.pth --exclude=*.ckpt -czf - -C D:/dl-efficientvim/efficientvim-study results" | tar -xzf - -C ~/Documents/Antigravity/efficientvim-study
```

---

## 四、常见小状况 3 秒自救

1. **忘了切分支，已经在 `main` 上改了一堆文件（但还没点提交）**：
   - 直接新建并切换分支 `git checkout -b feature/xxx`，所有未提交改动会自动无损带过去！
2. **Windows 终端跑训练前忘了激活环境**：
   ```cmd
   cd /d D:\dl-efficientvim\efficientvim-study
   .venv\Scripts\activate
   ```
   确认行首出现 `(.venv)` 再跑 `python -m efficientvim_study.cli ...`。
3. **最终答辩前冻结版本标签 `v1.0.0`（《工程规范》最终验收必须项）**：
   ```bash
   git checkout main && git pull origin main
   git tag -a v1.0.0 -m "Final submission version for EfficientViM CIFAR-100 study"
   git push origin v1.0.0
   ```
