# 四机携网与 MARTS 回归测试

在仓库根目录、`sim` 环境下执行：

```bash
PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}" python -m unittest discover -s scripts/test -p 'test_*.py'
```

覆盖开放绳网接触、承托计分、场景配置、MAPPO、时序残差、滑移反馈、三机 MARTS 与四机 INDI。未构建作者规划导出器时会跳过对应测试。Isaac Sim 四机直线回归见 [项目说明](../../README.md)。

旧场景验证程序及其当时的调用方式见 `git show archive/before-cleanup-20261223:scripts/test/README.md`。
