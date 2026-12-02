from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
F=R/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
frames=[]
for p in (R/'testing').rglob('evaluation_episodes.csv'):
    d=pd.read_csv(p); d['method']=p.relative_to(R/'testing').parts[0]; d['train_seed']=p.parent.name; frames.append(d)
df=pd.concat(frames,ignore_index=True)
expected={'q_learning':540,'dqn':540,'double_dqn':540,'rule_based':180}
assert df.groupby('method').size().to_dict()==expected, 'Incomplete experiment'
assert not df.duplicated(['method','train_seed','density','ego_route','seed']).any()
for _,g in df.groupby(['method','train_seed']):
    assert len(g)==180 and len(g.groupby(['density','ego_route']))==9
    assert set(g.seed)==set(range(1000,1020))
df['safe_pass']=(df.outcome=='passed').astype(float)
df.groupby(['method','train_seed']).agg(safe_pass_rate=('safe_pass','mean'),mean_reward=('reward','mean'),lane_changes=('lane_changes_completed','mean')).to_csv(R/'testing'/'per_training_seed.csv',encoding='utf-8-sig')
df.to_csv(R/'testing'/'all_episodes.csv',index=False,encoding='utf-8-sig')
summary=df.groupby('method').agg(episodes=('safe_pass','size'),safe_pass_rate=('safe_pass','mean'),collision_rate=('collision','mean'),red_violation_rate=('red_light_violation','mean'),mean_reward=('reward','mean'),lane_changes=('lane_changes_completed','mean')).reset_index()
times=df[df.safe_pass==1].groupby('method').pass_time_s.mean()
summary['successful_pass_time_s']=summary.method.map(times)
summary.to_csv(R/'testing'/'comparison.csv',index=False,encoding='utf-8-sig')
scenario=df.groupby(['method','density','ego_route']).agg(episodes=('safe_pass','size'),safe_pass_rate=('safe_pass','mean'),mean_reward=('reward','mean'),mean_lane_changes=('lane_changes_completed','mean')).reset_index()
scenario.to_csv(R/'testing'/'per_scenario.csv',index=False,encoding='utf-8-sig')
fig,axs=plt.subplots(1,3,figsize=(14,4))
for ax,col,label in zip(axs,['safe_pass_rate','successful_pass_time_s','lane_changes'],['安全通行率','成功回合平均通行时间 / 秒','每回合完成换道次数']):
    ax.bar(summary.method,summary[col],color=['#4c78a8','#f58518','#54a24b','#b279a2']); ax.set_title(label); ax.tick_params(axis='x',rotation=20)
    if col=='safe_pass_rate':ax.set_ylim(0,1)
fig.suptitle('独立测试：3种密度 × 3条路线 × 每组20回合；学习算法3个训练种子');fig.tight_layout();fig.savefig(F/'test_comparison.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4))
for algo in ['q_learning','dqn','double_dqn']:
    logs=[pd.read_csv(p) for p in (R/'training'/algo).glob('*/training_log.csv')]
    for ax,col in zip(axs,['reward','passed_intersection']):
        data=pd.concat([x.set_index('episode')[col].rolling(20,min_periods=1).mean() for x in logs],axis=1)
        mean=data.mean(axis=1);std=data.std(axis=1);ax.plot(mean.index,mean,label=algo);ax.fill_between(mean.index,mean-std,mean+std,alpha=.15)
for ax,title in zip(axs,['训练奖励（20回合平滑）','训练通过比例（含探索动作）']):ax.set_title(title);ax.set_xlabel('训练回合');ax.legend()
fig.suptitle('三次独立训练：均值与标准差');fig.tight_layout();fig.savefig(F/'training_curves.png',dpi=180);plt.close(fig)
pivot=df.groupby(['method','density','ego_route']).safe_pass.mean().unstack(['density','ego_route'])
fig,ax=plt.subplots(figsize=(12,4));im=ax.imshow(pivot.values,vmin=0,vmax=1,cmap='YlGnBu');ax.set_xticks(range(len(pivot.columns)),[f'{a}\n{b}' for a,b in pivot.columns]);ax.set_yticks(range(len(pivot)),pivot.index)
for i in range(len(pivot)):
 for j in range(len(pivot.columns)):ax.text(j,i,f'{pivot.iloc[i,j]:.0%}',ha='center',va='center',color='white' if pivot.iloc[i,j]>.65 else 'black')
ax.set_title('各密度、各出口的安全通行率');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(F/'scenario_comparison.png',dpi=180);plt.close(fig)
table='| '+' | '.join(summary.columns)+' |\n| '+' | '.join(['---']*len(summary.columns))+' |\n'
for row in summary.itertuples(index=False,name=None):
    table+='| '+' | '.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in row)+' |\n'
seed_view=pd.read_csv(R/'testing'/'per_training_seed.csv',index_col=[0,1])
seed_rates=seed_view.reset_index().groupby('method').safe_pass_rate.agg(['mean','std','min','max'])
seed_table='| 方法 | 三个训练种子通行率均值 ± 标准差 | 种子范围 |\n| --- | ---: | ---: |\n'
for method,row in seed_rates.iterrows():
    spread='—' if pd.isna(row['std']) else f"{row['std']:.1%}"
    seed_table+=f"| {method} | {row['mean']:.1%} ± {spread} | {row['min']:.1%}–{row['max']:.1%} |\n"
route_view=scenario.groupby(['method','ego_route']).safe_pass_rate.mean().unstack()
route_table='| 方法 | 直行 | 左转 | 右转 |\n| --- | ---: | ---: | ---: |\n'
for method,row in route_view.iterrows(): route_table+=f"| {method} | {row['straight']:.1%} | {row['left']:.1%} | {row['right']:.1%} |\n"
text=f'''# 随机起点与换道任务：训练和独立测试

Q-learning、DQN、Double DQN 分别使用种子42、43、44训练，每次200回合。主车从北侧随机位置、随机车道出发，SUMO预先指定直行、左转或右转路线，策略控制加速度和换道。训练混合低、中、高交通密度。

测试使用最终模型、关闭探索，测试种子从1000开始；每个密度和路线组合20回合。每个学习算法共540次测试，规则基线180次。不同训练种子重复使用相同的180个测试场景，不能将540次视为540个独立场景。

## 测试汇总

{table}

各学习算法三个训练种子的安全通行率为：

{seed_table}

按路线汇总（每条路线再平均低、中、高密度）：

{route_table}

规则基线是人工规则控制器，不参与训练。它在这次测试的 180 个回合中全部安全通行；学习方法尚未达到它的表现。三个学习算法的种子间表现有波动，尤其 Double DQN 种子43明显低于种子42和44。每种学习算法训练200回合，结果显示仍有较多超时，不能据此宣称模型已收敛。

通行时间只统计成功回合；低成功率方法的成功通行时间可能存在幸存者偏差。换道次数衡量行为频率，不代表越多越好。DQN 的高换道次数伴随较低的整体成功率，可能存在频繁换道或策略不稳定现象，仍需检查动作和奖励设计。安全通行以进入指定出口、未碰撞、未闯红灯、未传送为准；SUMO 本身仍执行交通安全约束，安全结果不能全部归因于学习策略。

![测试比较](figures/test_comparison.png)

![分场景比较](figures/scenario_comparison.png)

## 训练过程

![训练曲线](figures/training_curves.png)

训练曲线包含探索动作，不能直接当成独立测试成绩。200回合属于第一轮比较，需要结合后期曲线与种子差异判断是否充分收敛。环境保留SUMO的安全约束，安全表现不能全部归因于策略自身。

## 文件组织

- `training/算法/seed_种子/`：训练日志。
- `testing/算法/seed_种子/`：逐回合测试与场景汇总。
- `testing/comparison.csv`、`per_training_seed.csv`、`per_scenario.csv`：总体、跨训练种子与分场景汇总。
- `figures/`：训练、测试、分场景对比图。
- `source/`：本次运行的独立代码快照及模型。
- `logs/`：全部执行日志；`config.json`：参数和代码文件哈希。
'''
(R/'实验说明.md').write_text(text,encoding='utf-8')
print(summary.to_string(index=False))
