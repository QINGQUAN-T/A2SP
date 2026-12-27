# PUBLISH.md — 发布操作清单（GitHub → Zenodo）

维护者用。**当前清单版本：v0.2.1 修正发布**。concept DOI 保持为 10.5281/zenodo.23883288。

## 0. 发布前验证

```bash
python run_tests.py
python -m pytest -q
python examples/ex2_polymer.py --quick
python examples/ex3_machine.py --quick
python examples/ex1_rumor.py --quick
python -m pip install ".[dev]"
A2SP_TEST_INSTALLED=1 python -m pytest -q   # Windows PowerShell 用法见下
```

Windows PowerShell 下安装后回归：

```powershell
$env:A2SP_TEST_INSTALLED='1'
python -m pytest -q
Remove-Item Env:A2SP_TEST_INSTALLED
```

版本号映射：Python 包/PyPI 使用 `0.2.1`（PEP 440）；git tag、Zenodo 和 CITATION.cff 使用 `v0.2.1`。`tests/test_validation.py::test_l3_version_consistency` 自动核对三处一致。

## 1. 本版修正要点

- 明确跨领域扩展契约：共享轨迹不等于共享完整终态理论；补齐状态、载体、κ、账本、终态、观测量和独立锚点说明。
- 修正机器通道术语：α > 1 是单位点正动力学门控，总速率交叉点为 α = 2；终端库存为系综观测量；r > 1 为富燃料完全转化。
- `alpha_invert` 默认搜索区间扩展为 1e-6 至 1e6，无根和多根均抛出明确的 `ValueError`，并支持自定义区间。
- 修复极端比例中间溢出、积分控制参数检查和非有限速率输入。
- 修复随机模拟在事件预算恰好等于自然终止事件数时的截断误报。
- 所有数值锚点在 pytest 下均可真实失败；CI 增加安装后完整回归。

## 2. 提交与发布

```bash
git add -A
git commit -m "A2SP v0.2.1: clarify domain adapters and harden inversion and validation"
git push origin main
git tag -a v0.2.1 -m "A2SP v0.2.1: domain-adapter and robustness corrections"
git push origin v0.2.1
```

在 GitHub Releases 选择 `v0.2.1` 发布。Zenodo 在同一 concept 下创建新版本 DOI；concept DOI 不变。

## 3. 发布后核对

- [ ] `python -c "import a2sp; print(a2sp.__version__)"` 输出 `0.2.1`。
- [ ] Zenodo 版本为 `v0.2.1`，描述与 `.zenodo.json` 一致。
- [ ] CITATION.cff 的 DOI 仍为 concept DOI。
- [ ] README 的中英文扩展指南、验证层级和机器术语一致。
- [ ] GitHub Actions 的源码测试、三个示例和安装后 pytest 全部通过。

## 后续文献维护

- 聚合理论论文正式发表后，将 ChemRxiv 引用更新为期刊版本。
- 分子机器通道若形成配套论文或数据，新增 references 条目并同步中英文 README。
