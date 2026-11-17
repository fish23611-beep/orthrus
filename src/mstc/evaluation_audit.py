"""Independent full CSV audit with positional parsing and bounded arrays."""
import csv
import io
import math
from pathlib import Path
import numpy as np


class PositionalDictWriter:
    """Same csv dialect/field order/float repr as DictWriter, fewer temporary maps."""
    def __init__(self,handle,fieldnames):
        self.fieldnames = list(fieldnames);self.writer = csv.writer(handle)
        self.fields = set(self.fieldnames)

    def writeheader(self):self.writer.writerow(self.fieldnames)

    def writerow(self,row):
        if row.keys()-self.fields:raise ValueError('dict contains fields not in fieldnames')
        return self.writer.writerow([row.get(k,'') for k in self.fieldnames])

    def writerows(self,rows):
        for row in rows:self.writerow(row)


def audit_events(target, *, count, start, labels, threshold, top_nodes):
    """Re-read every exported event, independently rebuild Top-5 and proxy CSV.

    Positional parsing avoids 14.6M dictionaries. Arrays bound memory to 10 bytes
    per event instead of lists of Python objects. All rows/order/type scores are
    still checked. No calibration or thresholds are fitted here.
    """
    truth=np.empty(count,dtype=np.int8);prediction=np.empty(count,dtype=np.int8);scores=np.empty(count,dtype=np.float64)
    observed=set();agg=top_nodes();n=0
    with (target/'event_predictions.csv').open(newline='',buffering=4*1024**2) as src,(target/'event_endpoint_proxy_predictions.csv').open('x',newline='',buffering=4*1024**2) as dst:
        reader=csv.reader(src);header=next(reader);indices={k:header.index(k) for k in ('event_index','srcnode','dstnode','score_calibrated','score_type_calibrated','score_mode')}
        if len(set(header))!=len(header):raise ValueError('duplicate event CSV fields')
        ix,ss,dd,vv,tt,mm=(indices[k] for k in ('event_index','srcnode','dstnode','score_calibrated','score_type_calibrated','score_mode'))
        writer=csv.writer(dst);writer.writerow(['event_index','y_true_endpoint_proxy','y_hat_event_aux','score_calibrated'])
        for row in reader:
            if len(row)!=len(header) or n>=count:raise ValueError('event row/count mismatch')
            idx=int(row[ix]);s=int(row[ss]);d=int(row[dd]);v=float(row[vv])
            if idx!=start+n or not math.isfinite(v):raise ValueError('event export coverage/order')
            if v!=float(row[tt]) or row[mm]!='type':raise ValueError('not type-only')
            y=int(s in labels or d in labels);pr=int(v>threshold)
            truth[n]=y;prediction[n]=pr;scores[n]=v;writer.writerow([idx,y,pr,v]);agg.add(s,d,v)
            observed.add(s);observed.add(d);n+=1
    if n!=count:raise ValueError('incomplete TEST coverage')
    return truth,prediction,scores,observed,agg
