"""Summarize completed batches without pooling training, selections or step sizes."""

import argparse
from collections import Counter
import csv
from statistics import median
from pathlib import Path

from research.common.runtime import read
from .evaluate import paired_difference


def comparisons(root):
    lines = []
    for info in sorted(root.rglob('*-develop.json')):
        directory = info.parent
        if directory.name!='model' and not directory.name.startswith('selection-'):
            continue
        scores = read(info)
        lines.append(f"- {directory.relative_to(root)}，各路线开发安全 / 严格："+
                     '，'.join(f"{route} {item['actual']}/{item['passed']}（各 {item['count']} 例）" for route,item in scores.items()))
    final = root/'final'
    if not all((final/f'{method}-acceptance.json').exists() for method in ('M3','R1','R2')):
        return lines+['独立对照未完成，不能据训练回合或单批开发结果判断学习或域随机化收益。']
    groups = {method:[] for method in ('M3','R1','R2')}
    for path in sorted((final/'episodes').glob('*/episodes.csv')):
        cfg = read(path.parent/'config.json')
        if cfg['domain']=='wide' and cfg['ms']==2 and cfg['route']!='s-curve' and cfg['count']==90:
            with path.open() as stream:
                groups[cfg['method']].extend(csv.DictReader(stream))
    if any(len(rows)!=360 for rows in groups.values()):
        raise ValueError('Incomplete paired comparison')
    for baseline in ('M3','R1'):
        for key,title in [('actual','安全'),('passed','严格')]:
            result = paired_difference(groups[baseline],groups['R2'],key)
            lower,upper = result['ci95']
            lines.append(f"- R2 相对 {baseline}，四条已见扩展路线 360 对的{title}成功差值 {result['change']:+.1%}，"
                         f"配对 bootstrap 95% 区间 [{lower:+.1%}, {upper:+.1%}]，增 {result['gains']} 例、减 {result['losses']} 例。")
    return lines


def summarize(root):
    summary = root/'summary.md'
    lines = ['# 四机携网 Stage 7–8 实验记录','',
             '仅限 Isaac Sim 4.1。各行独立计分，录像和训练不补入独立验收。缺失独立测试时为**未验收**。','',
             '## 当前结论','',summary.read_text().strip() if summary.exists() else '','',
             '<details>','<summary>训练、早期诊断及全部逐批结果</summary>','',*comparisons(root),'',
             'M3：延迟定位、机网标记与 IMU 估计 → MINCO 交会与连续运输 → 预测卸载、四角约束分配、双环 INDI。',
             'R1 / R2：同一控制器叠加 16 ms 循环 PPO 四机 XYZ 残差，分别用原范围和联合随机化训练。物体真值只供物理、奖励和计分。',
             '实际运到要求通过走廊且终点承托停稳；高速安全另要求首触前实测速率 >4.5 m/s、同段运输资格、无停车和安全失败；严格另查时限、不失托及弯窗。',
             '预承托没有捕捉阶段，低速不计高速。表中失分主因互斥，逐例 CSV 另保留全部安全故障。',
             '复现步骤见 [研究入口](../../research/capture/README.md)。','',
             '## 训练进度','', '| 方案 | 恢复步 | 新增步 | 累计有效策略步 | 已更新批次（累计） | 最近 Actor 权重变化范数 |', '|---|---:|---:|---:|---:|---:|']
    updates = {}
    for path in root.rglob('update.json'):
        info = read(path)
        group = str(path.parents[2].relative_to(root))
        if info['steps']>updates.get(group,{}).get('steps',0):
            updates[group] = info
    for group,info in sorted(updates.items()):
        resume = root/group/'resume.json'
        previous = read(resume)['steps'] if resume.exists() else 0
        lines.append(f"| {group} | {previous} | {info['steps']-previous} | {info['steps']} | {info['batches']} | {info['actor_change']:.5g} |")
    if (root/'checks/physics.json').exists():
        check = read(root/'checks/physics.json')
        lines += ['',f"直线物理抽查 2 / 1 ms：共同安全 {check['joint']['actual']}/9，共同严格 {check['joint']['passed']}/9；"
                  f"两档最大重叠 {check['max_depth'][0]:.2f} / {check['max_depth'][1]:.2f} mm，释放前最大漂移 {1000*max(check['max_drift']):.3f} mm。"]
    notes = root/'analysis.md'
    if notes.exists():
        lines += ['',notes.read_text().strip()]
    details = []
    lines += ['','## 非训练批次','',
              '| 目录 / 入口 | 方法 | 场景 | ms | 分母 | 高速捕捉 | 运到 | 高速安全 | 严格 | 失分主因 |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---|']
    for path in sorted(root.rglob('episodes.csv')):
        folder = path.parent
        cfg = read(folder/'config.json')
        if (cfg.get('train') and not cfg.get('probe')) or cfg.get('video') or (folder/'abort.json').exists():
            continue
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows)!=cfg['count'] or not rows:
            continue
        factors = [key for key in ('clearance_mm','yield_mm','bend_gain','pitch_mm','fast_pitch_mm','release_lead_ms',
                                   'heave_gain','lift_lead_ms','inward_mm','preview_hold','axial_gain','response_gain',
                                   'bow_mm','settle_gain','drop_limit') if key in rows[0]]
        if factors:
            for key in dict.fromkeys(tuple(row[field] for field in factors) for row in rows):
                group = [row for row in rows if tuple(row[field] for field in factors)==key]
                totals = [sum(int(row[field]) for row in group) for field in ('captured','arrived','actual','passed')]
                reasons = Counter(row['reason'] for row in group if row['reason'])
                failure = '，'.join(f'{name} {count}' for name,count in reasons.items()) or '无'
                label = '，'.join(f'{name}={value}' for name,value in zip(factors,key))
                peak = max(float(row['depth_mm']) for row in group)
                tip = max(float(row['tip_mm']) for row in group)
                lines.append(f"| [{folder.name}]({path.relative_to(root)}) | {cfg['method']} | {label} | {cfg['ms']} | {len(group)} | "
                             f"{totals[0]} | {totals[1]} | {totals[2]} | {totals[3]} | {failure}；重叠 {peak:.1f} / 绳端 {tip:.1f} mm |")
            continue
        if cfg.get('compare'):
            for method in ('M3','R1','R2'):
                group = [row for row in rows if row['method']==method]
                totals = [sum(int(row[key]) for row in group) for key in ('captured','arrived','actual','passed')]
                reasons = Counter(row['reason'] for row in group if row['reason'])
                failure = '，'.join(f'{name} {count}' for name,count in reasons.items()) or '无'
                lines.append(f"| [{folder.name}]({path.relative_to(root)}) | {method} | {cfg['domain']}，滞后 {cfg.get('lag',0)*8} ms | {cfg['ms']} | {len(group)} | "
                             f"{totals[0]} | {totals[1]} | {totals[2]} | {totals[3]} | {failure} |")
            continue
        def total(key):
            return sum(int(row[key]) for row in rows) if key in rows[0] else '—'
        label = cfg.get('domain',cfg.get('stage','预承托'))
        if cfg.get('brake_filter'):
            label += ' 平滑制动'
        if cfg.get('overlap'):
            label += ' 重叠'+str(cfg['overlap'])
        reasons = Counter(row.get('reason') or row.get('failures') or ('bend' if row.get('difficulty')=='0' else '其他') for row in rows if not int(row['passed']))
        failure = '，'.join(f'{name} {count}' for name,count in reasons.items()) or '无'
        name = str(folder.relative_to(root))
        if 'detection_s' in rows[0]:
            delays = [(float(row['detection_s'])-float(row['first_s']))*1000 for row in rows if row['detection_s'] and row['first_s']]
            delay = f'{median(delays):.1f}' if delays else '—'
            shapes = []
            for shape in ('cube','box','sphere'):
                group = [row for row in rows if row['shape']==shape]
                shapes.append(f"{sum(int(row['passed']) for row in group)}/{len(group)}" if group else '—')
            tip = max(float(row['tip_mm']) for row in rows)
            details.append(f"| {folder.name} | {' | '.join(shapes)} | {total('false_positive')} | {delay} | {tip:.1f} |")
        fast = total('actual') if label not in ('low','empty') else '—'
        lines.append(f"| [{name}]({path.relative_to(root)}) | {cfg['method']} | {label} | {cfg['ms']} | {len(rows)} | "
                     f"{total('captured')} | {total('arrived')} | {fast} | {total('passed')} | {failure} |")
    lines += ['', '## 形状与安全诊断','',
              '| 批次 | 正方体严格 | 长方体严格 | 球体严格 | 提前确认 | 确认延迟中位 ms | 最大伸长 mm |',
              '|---|---:|---:|---:|---:|---:|---:|',*details,'','## 独立验收','']
    results = sorted(root.rglob('*-acceptance.json'))
    if not results:
        lines.append('未验收。开发、诊断与训练样本不能证明泛化达标。')
    for path in results:
        for name,stats in read(path).items():
            if 'stage7' in stats:
                scores = stats['stage7']
                lines.append(f"- {path.stem} / {name}：共同安全 {scores['common']['actual']}/18，共同严格 {scores['common']['passed']}/18，基本 {stats['basic']}，理想 {stats['ideal']}，原实用 {scores['practical']}，原严格 {scores['strict']}。")
    lines += ['','</details>','','## 原生实录','']
    for path in sorted(root.rglob('live.json')):
        info = read(path)
        row = info['episode']
        lines.append(f"- [{info['scene']} · {info['controller']} · {info['route']} · {info['physics_ms']} ms]"
                     f"({path.with_suffix('.mp4').relative_to(root)})：{row['shape']} {1000*row['mass']:.0f} g，运到 {row['arrived']}，安全 {row['actual']}，严格 {row['passed']}（{row['reason'] or '通过'}），计分 {info['score_s']:.3f} s，录像结束 {info['end_s']:.3f} s，已解码 {info['decoded']['nb_read_frames']} 帧。")
    output = root/'README.md'
    output.write_text('\n'.join(lines)+'\n')
    print(output)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    summarize(parser.parse_args().root)
