"""
Three tier records
A. Compact Rank Units

高频、简单、只依赖 rank 数量的牌型(Sparse Rank Counts)：
- n-of-a-kind（1～5）
- 普通五顺
  
  每个 rank 一个 byte，最多 15 bytes。

B. Explicit Action Records

低频、需要额外属性的牌型：
- 同花顺
- 其他特殊牌型
  
  只枚举当前玩家初始手牌实际能组成的具体动作。

C. Dynamic Composite Actions

根据当前手牌和桌面牌型动态生成：
- 三带二
- 四带一
- 其他复合牌型
"""