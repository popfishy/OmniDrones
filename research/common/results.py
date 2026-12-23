"""Shared outcome labels and paired-study statistics."""

from math import sqrt


def outcome(record):
    if 'transport_pass' in record:
        if int(record['transport_pass']):
            return 'transport complete'
        if not int(record['settled']) and float(record['stage_success']):
            return 'late pickup'
        if int(record['lost']):
            return 'support interrupted'
        return ', '.join(key[5:] for key in record if key.startswith('fail_') and float(record[key])) or 'timeout'
    if float(record['depth_stop_s']):
        return 'depth stop'
    if int(record['passed']):
        return 'complete'
    if float(record['stage_success']):
        return 'complete but below speed'
    return ', '.join(key[5:] for key in record if key.startswith('fail_') and float(record[key])) or 'timeout'


def interval(wins, count):
    quantile = 1.95996398454
    rate = wins / count
    center = rate + quantile**2 / (2 * count)
    radius = quantile * sqrt((rate * (1 - rate) + quantile**2 / (4 * count)) / count)
    scale = 100 / (1 + quantile**2 / count)
    return f'{wins}/{count} ({(center-radius)*scale:.1f}–{(center+radius)*scale:.1f}%)'
