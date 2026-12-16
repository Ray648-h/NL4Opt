# TeamLong（第3名 span+attack 改动后）模型输出 → 求解器 验证报告

- 样本数：99（dev.jsonl，greedy 解码）
- 声明级检查通过率：parser=1.000, vars=1.000, dir=1.000, obj=0.939, cons=0.576, vtype=1.000

## 求解结果（分层）

| 指标 | 数值 |
|---|---|
| GT 本身可解 (optimal) | 90 |
| GT 不可行 (infeasible) | 6 |
| GT 无界 (unbounded) | 3 |
| 在 GT 可解的 90 个中，pred 也解出最优 | 86（0.956）|
| 其中最优值与 GT 一致 | 56（0.622）|

## 验证表

| 样本 | 约束类型 | Parser | 变量 | 目标方向 | 目标函数 | 约束 | 变量类型 | pred状态 | gt状态 | 最优值一致 | 预测最优 | GT最优 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -640645082 | linear,xy | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 894.4444444444443 | 894.4444444444443 |
| 892653388 | linear,ratio | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 10000.0 | 10000.0 |
| 793774916 | upperbound,sum | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 530.0 | 530.0 |
| 1962552394 | linear,upperbound,ratio | Y | Y | Y | N | Y | Y | optimal | optimal | N | 684000.0 | 524000.0 |
| 2117951416 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 124.468085106383 | 124.468085106383 |
| -176363722 | linear,lowerbound | Y | Y | Y | Y | N | Y | infeasible | optimal | N | None | 46400.0 |
| -1501301743 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 64166.666666666664 | 64166.666666666664 |
| -106908195 | lowerbound,linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 10000.0 | 30000.0 |
| 368302984 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 800.0 | 1000.0 |
| -1904284746 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 75000.0 | 16428.571428571428 |
| -580767881 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 0.0 | 0.0 |
| 1775140418 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 1875.0 | 1051.4705882352944 |
| -551748874 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 10.0 | 10.0 |
| -927748635 | sum,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 25000.0 | 25000.0 |
| -934921495 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 19200.0 | 19199.999999999996 |
| 1213406437 | lowerbound,ratio,sum | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 585.0 | 585.0 |
| 2042898874 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 5461.538461538461 | 5461.538461538461 |
| 1778958258 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 800.0 | 400.0 |
| -996226930 | lowerbound,xby | Y | Y | Y | Y | Y | Y | unbounded | unbounded | N | None | None |
| 1670020945 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 13333.333333333334 | 5000.0 |
| -1684549839 | linear,upperbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 2960.0 | 2960.0 |
| -188381292 | sum,lowerbound,xby,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 100000.0 | 100000.0 |
| -1577213425 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 2000.0 | 2000.0 |
| 1319496932 | sum,linear | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 8400.0 | 8400.0 |
| 584268166 | linear,xy,lowerbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 194.77777777777777 | 194.77777777777777 |
| 562583112 | linear,xy | Y | Y | Y | Y | N | Y | infeasible | optimal | N | None | 800.0 |
| -1188104412 | lowerbound,xby,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 61.53846153846154 | 61.53846153846154 |
| -156815021 | linear,lowerbound,ratio | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 322.2222222222223 | 322.2222222222223 |
| 690843809 | linear,xy | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 208.4 | 208.4 |
| -1194187124 | xby,lowerbound,linear | Y | Y | Y | Y | Y | Y | infeasible | infeasible | N | None | None |
| -491780757 | linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 116.84210526315789 | 116.84210526315789 |
| 901713880 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 5.5 | 5.5 |
| -458048177 | linear,ratio | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 105.75 | 105.75 |
| -1303541177 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 171.42857142857142 | 171.42857142857142 |
| 947008343 | xby,upperbound,lowerbound,sum | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 412.5 | 412.5 |
| 471112257 | linear | Y | Y | Y | Y | N | Y | infeasible | optimal | N | None | 12.6 |
| 882129265 | linear,sum | Y | Y | Y | Y | N | Y | optimal | optimal | N | 7.0 | 1456.0000000000002 |
| 648491494 | linear,xby | Y | Y | Y | Y | N | Y | optimal | optimal | N | 3500.0 | 43.75000000000001 |
| -356853555 | linear,ratio,lowerbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 66.66666666666667 | 66.66666666666667 |
| -1211890581 | upperbound,xby,sum,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 5800.0 | 3400.0 |
| -1603423876 | linear,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 12.5 | 14.166666666666666 |
| 343813684 | linear,xy,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 228.1428571428571 | 228.14285714285714 |
| 558300309 | linear,sum | Y | Y | Y | Y | N | Y | optimal | optimal | N | 20.0 | 130.0 |
| -1379231929 | linear | Y | Y | Y | Y | Y | Y | infeasible | infeasible | N | None | None |
| -1829385566 | ratio,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 1344.0170940170942 | 1344.0170940170942 |
| 542112273 | xy,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 53642.857142857145 | 53642.857142857145 |
| 1367844202 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 0.0 | 253.65853658536585 |
| 1030062804 | linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 306.0 | 306.0 |
| -1362864316 | linear,lowerbound,ratio | Y | Y | Y | Y | N | Y | optimal | optimal | N | 800.0 | 1894.7368421052631 |
| 1738481857 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 37.5 | 37.5 |
| -1003923679 | linear,xby,lowerbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 1555.5555555555557 | 1555.5555555555557 |
| 691521231 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 140.0 | 140.0 |
| 31495053 | xby,lowerbound,sum | Y | Y | Y | Y | Y | Y | unbounded | unbounded | N | None | None |
| 1122311364 | linear,upperbound,xy | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 253.33333333333334 | 253.33333333333334 |
| 1206867214 | linear,xy | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 71.28571428571429 | 71.28571428571429 |
| -1028228232 | linear,lowerbound,ratio | Y | Y | Y | Y | Y | Y | infeasible | infeasible | N | None | None |
| 381702316 | lowerbound,linear,ratio | Y | Y | Y | Y | N | Y | unbounded | unbounded | N | None | None |
| 1426711389 | linear,upperbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 2250.0 | 2250.0 |
| -1384117219 | linear,xby,upperbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 500.0 | 500.0 |
| 172061722 | xy,linear,sum | Y | Y | Y | Y | N | Y | optimal | optimal | N | 0.0 | 200.0 |
| 1455902979 | linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 850.0 | 850.0000000000001 |
| -188754660 | linear | Y | Y | Y | N | Y | Y | optimal | optimal | N | 1200.0 | 40.0 |
| -1091195781 | linear,lowerbound,ratio | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 405.0 | 405.0 |
| -920265113 | linear,xy,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 2000.0 | 1973.3333333333335 |
| -641246185 | linear,ratio,sum | Y | Y | Y | N | Y | Y | infeasible | infeasible | N | None | None |
| -668544637 | xby,ratio,linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 0.0 | 19512.19512195122 |
| -206261087 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 100.0 | 100.0 |
| -577606329 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 212.5 | 75.83333333333333 |
| -1784457731 | xy,upperbound,lowerbound | Y | Y | Y | Y | N | Y | unbounded | optimal | N | None | 465.0 |
| -1633326119 | lowerbound,linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 36.25 | 36.25 |
| -659035994 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 7520.0 | 7600.0 |
| -706167573 | sum,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 13500.0 | 13500.0 |
| -978446117 | xby,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 0.0 | 0.0 |
| 1062319269 | linear,lowerbound,ratio | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 8.5 | 8.5 |
| -537539268 | linear,xy,ratio | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 8.499999999999998 | 8.5 |
| 1947901559 | linear,ratio,lowerbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 45.88235294117647 | 45.88235294117647 |
| 1824796169 | linear,ratio,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 6025.0 | 100.0 |
| -1910834629 | linear,xy,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 5100.0 | 312.5 |
| -1292542531 | lowerbound,linear,xby | Y | Y | Y | N | Y | Y | optimal | optimal | N | 15000.0 | 818.1818181818182 |
| 2114430988 | upperbound,sum,lowerbound,xby | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 1350.0 | 1350.0 |
| -254808664 | linear,xby,lowerbound | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 34500.0 | 34500.0 |
| 85177523 | linear,ratio,upperbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 2099000.0 | 972.2222222222223 |
| -1873921235 | xby,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 1125.0 | 1125.0 |
| -654999513 | xby,upperbound,sum,lowerbound | Y | Y | Y | Y | N | Y | optimal | optimal | N | 260.0 | 210.0 |
| -594806556 | linear,xby | Y | Y | Y | Y | N | Y | optimal | optimal | N | 80.0 | 17.77777777777778 |
| 141730788 | linear,ratio | Y | Y | Y | Y | N | Y | optimal | infeasible | N | 15.463917525773196 | None |
| 439170086 | linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 250.0 | 250.0 |
| -1447728775 | xby,lowerbound,linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 1666.6666666666667 | 1456.6666666666667 |
| -955370712 | linear,sum | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 568.1818181818182 | 568.1818181818182 |
| -1389517053 | linear | Y | Y | Y | N | Y | Y | optimal | optimal | N | 335.6883116883117 | 23.064935064935064 |
| 137282577 | linear,xy | Y | Y | Y | Y | N | Y | optimal | infeasible | N | 27.5 | None |
| -1846151655 | linear,xby | Y | Y | Y | Y | N | Y | optimal | optimal | Y | 0.0 | 0.0 |
| 1392566545 | linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 32.72727272727273 | 32.72727272727273 |
| 38885939 | linear | Y | Y | Y | Y | N | Y | optimal | optimal | N | 400.0 | 240.0 |
| 709701618 | sum,lowerbound,linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 193333.3333333333 | 193333.3333333333 |
| 987782367 | linear,xby | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 46.66666666666667 | 46.66666666666667 |
| -2043853315 | linear,ratio,xby | Y | Y | Y | N | N | Y | optimal | optimal | N | 5000.0 | 78.57142857142857 |
| -279354943 | linear,ratio | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 158.78048780487802 | 158.78048780487802 |
| -1394768760 | linear | Y | Y | Y | Y | Y | Y | optimal | optimal | Y | 27.77777777777778 | 27.77777777777778 |

## 定位的问题

1. **Parser 失败**（0）：全部 99 个预测均可被 `ModelOutputXMLParser` 解析。
2. **GT 本身不可行**（6）：['-1028228232', '-1194187124', '-1379231929', '-641246185', '137282577', '141730788']。NL4Opt 声明形式不保证可行，此类样本「求解成功」无意义，已从最优值对比中剔除。
3. **GT 本身无界**（3）：['-996226930', '31495053', '381702316']。同上。
4. **GT 可解但 pred 不可行/无界**（4，模型真实错误）：[('-176363722', 'infeasible'), ('562583112', 'infeasible'), ('471112257', 'infeasible'), ('-1784457731', 'unbounded')]
5. **最优值不一致**（30，模型真实错误）：['-106908195', '-1211890581', '-1292542531', '-1362864316', '-1389517053', '-1447728775', '-1603423876', '-188754660', '-1904284746', '-1910834629', '-2043853315', '-577606329', '-594806556', '-654999513', '-659035994', '-668544637', '-920265113', '1367844202', '1670020945', '172061722', '1775140418', '1778958258', '1824796169', '1962552394', '368302984', '38885939', '558300309', '648491494', '85177523', '882129265']
6. **convert_to_canonical bug**（修正前后 GT 最优值/状态改变的 7 个）：
   - **xy RHS 泄漏**（`BALANCE_CONSTRAINT_2`，仅 `x≤y` 形式）：未清零 `row`，`np.ones` 的 1 漏进 RHS 及未涉及变量系数（`x≤y` 被转成 `x−y≤1` 而非 `x−y≤0`）。dev 中 14 个含 xy 的样本，其中 7 个修正后最优值改变。`xby`（`x≤3y`，`BALANCE_CONSTRAINT_1`）本身已清零，无此问题。
   - **linear terms 缺失泄漏**（`LINEAR_CONSTRAINT`）：未清零 `row`，terms 缺失的变量系数被置为 1 而非 0。dev 中 5 个受影响样本修正后最优值均不变（该约束非 binding）。
   - -640645082 [xy]: optimal/894.4444444444443 -> optimal/888.8888888888889
   - 584268166 [xy]: optimal/194.77777777777777 -> optimal/194.44444444444446
   - 690843809 [xy]: optimal/208.4 -> optimal/208.0
   - 343813684 [xy]: optimal/228.14285714285714 -> optimal/228.57142857142853
   - 542112273 [xy]: optimal/53642.857142857145 -> optimal/53571.42857142858
   - 1206867214 [xy]: optimal/71.28571428571429 -> optimal/71.42857142857143
   - -537539268 [xy,linear-leak]: optimal/8.5 -> optimal/0.0
