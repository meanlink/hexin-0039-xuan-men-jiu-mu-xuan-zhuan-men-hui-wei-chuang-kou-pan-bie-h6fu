# 旋门 · 旧木旋转门回位窗口判别

汀禾木作队在独立教室台架展示旧式旋门的半幅木模型。助教对照顺、逆两次松手后的角度曲线。旧纸簿只记最后角度，同样回中可掩盖中间返跳，正反试验经常取自不同的装配版本。旧签名也会被误用于改装后的台架。旋门连接原型档案、两向测量、返调标记与见证，给展陈课留可追溯的样本。项目内所有门体和记录为合成教具示例。

## 启动与角色

```sh
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:18388/health
docker compose exec -T backend python -m scripts.seed_demo
```

网关、后端和数据库在 18388、19388、17888，均绑定本机。用 `/openapi.json` 查路由。向 `POST /auth/login` 提交用户名和密码，其余受保护请求使用返回的 Bearer 凭证。

| 角色 | 演示账号及密码 | 工作 |
|---|---|---|
| admin | admin / admin-hexin-demo | 登记门体与参考曲线，独立见证 |
| operator | operator / operator-hexin-demo | 新开教具台架记录、两向采样、登记返调标签 |
| viewer | viewer / viewer-hexin-demo | 查门体、拟合与签收记录 |

## 10:20 台架 G-DELTA

1. 查 `/exhibit-doors/G-DELTA`，模型门回位容差为 0.6°。
2. 助教用 `POST /exhibit-doors/G-DELTA/bench-sessions` 开单。向 `/bench-sessions/{id}/traces` 分别记顺向和反向的七个角度点。
3. 两向均齐后调用 `POST /bench-sessions/{id}/assess`。持有相反符号的释放角才能归到对应方向。
4. 10:30 从 `/jobs/{id}` 查首诊，顺向拖滞而逆向返跳。本轮不能见证。
5. 返调后向 `/bench-sessions/{id}/marks` 提交 `AUD-FELT-R1` 工位牌标签。新版本须重新采集两向数据。
6. 11:00 复试两向均正常且末两点进入回位带。主管用 `POST /bench-sessions/{id}/witness` 独立见证。
7. 下次课从 `GET /bench-sessions/{id}` 查两版诊断与签发信息。台架允许开启下一次编号记录。

## 算法与后端

特征为末段平均回位误差、运动反向累计角度、开头两段平均回位速度，以及固定分析带的首次稳定时刻。模型将反向角度归一为同号，按门体弧度族训练高斯朴素贝叶斯，估计正常、拖滞、返跳后验。每类至少 8 组，每次入队用当前参考快照。

轻轴换装后量角器仍由人手读数，亚度级手抖会在单调回中曲线上堆出小反向增量，旧的 `reversal_deg=Σmax(0,Δ)` 会把一路回中误记成返跳。现管线在 `domain/return_classifier.py` 中改为手抖鲁棒特征：

- 反向累计加 `0.8°` 逐步死区（`deadband_reversal`），手抖级锯齿归零，真实返跳腿（归档样片每腿 ≥2.3°）基本保留；死区后累计 ≥`1.5°` 由形态学守卫确认为返跳。
- 末段以最后两点均值作为回位中心，容差外保留 `0.6°` 手抖余量判 `tail_settled`；原始“最后两点均在门体容差内”的结果仍原样存为 `within_band`，供独立见证与审计。
- 稳定时刻用手抖容差带计算，末尾仍抖时回报最后采样时刻，避免 `末点+1000` 哨兵把模型特征推出训练域。
- 高斯模型在鲁棒特征上训练，并对每条归档曲线做固定种子的手抖增广；参考快照按内容指纹缓存拟合模型，40 组并发共用同一模型。
- 模型后验与形态学守卫对账：无真实反向腿、尾段在手抖容差内且开头回位速度正常时，即使模型被抖动稳定时刻带偏也纠正为正常（`tremor_normal_override`）；拖滞由“尾段中心远超容差且开头慢速”守卫识别。

只有两向最终分类均为正常、且各自鲁棒末段回位成立，本次首诊才置 `ready`；否则置 `adjustment_required` 并由 `GET /bench-sessions/{id}` 的 `signing` 给出两向分类、模型后验、死区/原始反向量、`blockers` 与中文 `stop_reasons`（停签依据），每个方向的完整依据落在 `direction_judgments.basis`（迁移 `050_tremor_basis.sql` 新增列与 `revision_assessments.retry_count/signing_basis`）。

失败恢复与幂等：`POST /bench-sessions/{id}/assess` 对当前修订可重复调用——`recording` 才新建 job 与 `revision_assessments`；`queued`/已成功则回放同一 job；job `failed` 时重置**同一个 job 行**（保留入队时的参考快照）并令 `retry_count+1`，原台架单据此恢复结论，不新开评估单、不新增判定行（`direction_judgments` 按主键 upsert）、更不会触发见证。另有 `POST /jobs/{job_id}/retry` 与 `POST /bench-sessions/{id}/retry-assessment` 显式重试入口。见证仍为管理员独立动作，`ready` 且签发人非开单人方可 `POST .../witness`，重复见证返回 409，签名只落一次。worker（`core/queue_worker.py`）默认 8 个取单线程，各自连接并以 `FOR UPDATE SKIP LOCKED` 认领，支撑四十组同时送判在 2 秒内全部可回查。

服务包含 Nginx、FastAPI、Python worker、PostgreSQL、Redis。主要程序位于 `backend/domain`，SQL 在 `backend/migrations`。本地运行可先启动 db 和 redis，在 backend 安装 requirements 并配置连接，再运行 `uvicorn main:app`、`python -m core.queue_worker`（并发度可用 `WORKER_CONCURRENCY` 调整）。门体族、运动方向、状态见 `contracts.py` 和迁移 SQL。默认加载演示种子（含原 42 条与 36 条轻轴手抖归档变体，三类各 26 条），环境设置见 `.env.example`。许可证见 LICENSE。
