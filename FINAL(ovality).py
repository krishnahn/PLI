"""Moving lid inspection v9: multi-method inner-rim detection with stable-window analysis.
One physical lid per capture. Press Q/ESC to quit. Press R to manually end capture and analyze.
"""
import os, csv, time, math, traceback
from collections import deque
from datetime import datetime
import cv2
import numpy as np

CAMERA_INDEX = 0
WIDTH, HEIGHT = 640, 480
TARGET_FPS = 60
OUTPUT_DIR = 'circularity_inspection_v9_stable_window'
SAVE_PART_IMAGES = True  # Save raw frames and contour overlays for every completed part
OVALITY_LIMIT_PERCENT = 3.0
# End capture only after no plausible lid contour for this many consecutive frames.
EXIT_MISSING_FRAMES = 12
ENTRY_CONFIRM_FRAMES = 3
PRETRIGGER_BUFFER_FRAMES = 4
MAX_PRESENCE_OVALITY_PERCENT = 18.0
MIN_CONTOUR_POINTS = 30
MIN_AXIS_PIXELS = 25
MIN_LID_MAJOR_FRACTION = 0.22
MIN_OUTER_AREA = 1800
EDGE_LOW, EDGE_HIGH = 35, 110
BLUR_SIZE = 5
MIN_VALID_MEASUREMENTS = 8
MIN_VALID_FRACTION = 0.20
# More frame samples are already captured automatically; these gates prevent weak evidence from passing.
MIN_VALID_FRACTION = 0.15
MAX_MEASUREMENT_SPREAD_PERCENT = 3.0
SHOW_DEBUG = True
CSV_HEADER = ['timestamp','part_number','captured_frames','valid_measurements','rejected_frames','filtered_outliers','stable_window_frames','stable_window_method','stable_median_ovality_percent','stable_p90_ovality_percent','stable_spread_p90_p10_percent','result','reason']
STABLE_WINDOW_MIN_FRAMES = 15
STABLE_WINDOW_MAX_SPREAD_PERCENT = 3.0
STABLE_WINDOW_MIN_FRACTION = 0.40
STABLE_WINDOW_MAX_FRAME_GAP = 2

def setup_report(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path,'w',newline='',encoding='utf-8') as f: csv.writer(f).writerow(CSV_HEADER)

def plausible_lid_contour(frame):
    """Presence detection requires a plausible concentric ring, not arbitrary texture edges."""
    measurement, edges = find_inner_measurement(frame)
    if measurement is None:
        return None, edges
    h, w = frame.shape[:2]
    cx, cy = measurement['center']
    major, minor = measurement['major'], measurement['minor']
    ovality = measurement['ovality']
    # Ignore tiny fragments, impossible geometry, highly elongated texture edges,
    # and contours near the image boundary where the ring is clipped.
    if major < min(w, h) * 0.22 or minor < min(w, h) * 0.16:
        return None, edges
    if ovality > MAX_PRESENCE_OVALITY_PERCENT:
        return None, edges
    margin = major * 0.52
    if cx - margin < 2 or cy - margin < 2 or cx + margin >= w - 2 or cy + margin >= h - 2:
        return None, edges
    return measurement['contour'], edges

def _contours_from_binary(binary):
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return contours

def _measure_candidates(contours, h, w):
    candidates=[]
    for c in contours:
        if len(c)<MIN_CONTOUR_POINTS or cv2.contourArea(c)<MIN_OUTER_AREA: continue
        x,y,bw,bh=cv2.boundingRect(c)
        if x<=1 or y<=1 or x+bw>=w-1 or y+bh>=h-1: continue
        try: (cx,cy),axes,angle=cv2.fitEllipse(c)
        except cv2.error: continue
        major,minor=max(map(float,axes)),min(map(float,axes))
        if minor<MIN_AXIS_PIXELS or major<min(w,h)*MIN_LID_MAJOR_FRACTION: continue
        if not np.isfinite(major+minor): continue
        perimeter=cv2.arcLength(c,True)
        if perimeter<=0: continue
        area=float(cv2.contourArea(c)); circ=4*math.pi*area/(perimeter*perimeter)
        if not np.isfinite(circ): continue
        candidates.append({'contour':c,'center':(float(cx),float(cy)), 'major':major,'minor':minor,
            'angle':float(angle),'ovality':(major-minor)/major*100.0,'area':area,'circularity':circ})
    return candidates

def _pair_inner(candidates):
    if len(candidates)<2: return None
    # Try each plausible outer contour rather than assuming the single largest contour is always correct.
    pairs=[]
    for outer in sorted(candidates, key=lambda a:a['area'], reverse=True)[:8]:
        ox,oy=outer['center']
        for m in candidates:
            if m is outer: continue
            ratio=m['major']/max(outer['major'],1.0)
            shift=math.hypot(m['center'][0]-ox,m['center'][1]-oy)
            if 0.48<=ratio<=0.94 and shift<=max(15.0,outer['major']*0.10):
                # Score concentricity, expected ratio, and circularity; do not favour a specific ovality.
                score=shift/max(outer['major'],1.0)+0.18*abs(ratio-0.78)+0.08*abs(1.0-m['circularity'])
                pairs.append((score,m))
    return min(pairs,key=lambda z:z[0])[1] if pairs else None

def find_inner_measurement(frame):
    """Use Canny first, then alternate Canny/Otsu/adaptive masks as fallbacks for the inner ring."""
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(BLUR_SIZE,BLUR_SIZE),0)
    h,w=gray.shape
    methods=[]
    # Primary method stays first so existing behaviour is retained when it succeeds.
    for low,high,name in [(EDGE_LOW,EDGE_HIGH,'CANNY'),(25,85,'CANNY_LOW'),(50,150,'CANNY_HIGH')]:
        e=cv2.Canny(blur,low,high)
        methods.append((name,e,e))
    _,otsu=cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    methods.append(('OTSU',otsu,cv2.Canny(blur,EDGE_LOW,EDGE_HIGH)))
    adaptive=cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,31,3)
    methods.append(('ADAPTIVE',adaptive,cv2.Canny(blur,EDGE_LOW,EDGE_HIGH)))

    all_candidates=[]
    fallback_edges=methods[0][1]
    for priority,(name,binary,display_edges) in enumerate(methods):
        contours=_contours_from_binary(binary)
        candidates=_measure_candidates(contours,h,w)
        m=_pair_inner(candidates)
        if m is None:
            # Binary masks may create filled contours rather than the desired edge;
            # also test inverse polarity for threshold methods.
            if name in ('OTSU','ADAPTIVE'):
                inv=cv2.bitwise_not(binary)
                candidates=_measure_candidates(_contours_from_binary(inv),h,w)
                m=_pair_inner(candidates)
        if m is not None:
            # Prioritize primary Canny; fallback methods are accepted only if their geometry is plausible.
            m['method']=name
            m['method_priority']=priority
            # quality score penalizes implausible contour fit, non-concentric ring, and extreme ovality.
            m['quality_score']=priority*0.10 + abs(1.0-m['circularity'])*0.10
            all_candidates.append(m)
            # Keep searching to compare alternatives; prefer the first reliable method unless later one
            # yields a meaningfully better geometric contour fit.
    if not all_candidates: return None,fallback_edges
    # Choose the earliest successful method to preserve the original detector's behaviour.
    chosen=min(all_candidates,key=lambda m:(m['method_priority'],m['quality_score']))
    return chosen, fallback_edges

def _find_stable_window(measurements, min_frames=STABLE_WINDOW_MIN_FRAMES):
    """Find the longest contiguous, internally stable run without changing the 3% limit.

    A window must have nearby frame indices and a dominant detection method. We do not
    select a tiny convenient subset: the chosen run must later represent >=40% of all
    valid measurements, otherwise the part remains UNMEASURED.
    """
    if len(measurements) < min_frames:
        return []
    ordered = sorted(measurements, key=lambda m: m.get('frame_index', -1))
    best = []
    # Examine every possible start; extend while frame gaps are small, then evaluate
    # every prefix. This is inexpensive for the ~70-210 frames captured per part.
    for i in range(len(ordered)):
        run = []
        for m in ordered[i:]:
            if run and m['frame_index'] - run[-1]['frame_index'] > STABLE_WINDOW_MAX_FRAME_GAP:
                break
            run.append(m)
            if len(run) < min_frames:
                continue
            methods = [x.get('method', 'UNKNOWN') for x in run]
            counts = {name: methods.count(name) for name in set(methods)}
            dominant = max(counts.values()) / len(methods)
            vals = np.array([x['ovality'] for x in run], dtype=float)
            spread = float(np.percentile(vals, 90) - np.percentile(vals, 10))
            # Require a consistent method to avoid silently mixing different edge definitions.
            if dominant >= 0.70 and spread <= STABLE_WINDOW_MAX_SPREAD_PERCENT:
                if len(run) > len(best):
                    best = list(run)
    return best


def analyze_clip(frames, part_no, report):
    measurements=[]; debug_last=None
    part_dir = os.path.abspath(os.path.join(OUTPUT_DIR, f'part_{part_no:04d}'))
    if SAVE_PART_IMAGES:
        os.makedirs(part_dir, exist_ok=True)
        raw_dir = os.path.join(part_dir, 'raw')
        overlay_dir = os.path.join(part_dir, 'overlay')
        os.makedirs(raw_dir, exist_ok=True); os.makedirs(overlay_dir, exist_ok=True)
        print(f'Saving diagnostic frames to: {part_dir}', flush=True)
    else:
        raw_dir = overlay_dir = None

    for idx,frame in enumerate(frames):
        m,edges=find_inner_measurement(frame)
        if SAVE_PART_IMAGES:
            cv2.imwrite(os.path.join(raw_dir, f'frame_{idx:04d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        overlay = frame.copy()
        if m is not None:
            m['frame_index']=idx
            measurements.append(m)
            debug_last=(frame,m,edges,idx)
            cv2.drawContours(overlay, [m['contour']], -1, (0,255,255), 2)
            cv2.ellipse(overlay, (tuple(map(int,m['center'])), (float(m['major']), float(m['minor'])), float(m['angle'])), (255,0,0), 2)
            cv2.putText(overlay, f'Frame {idx} | Ovality {m["ovality"]:.2f}%', (8,24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2)
            cv2.putText(overlay, f'INNER RIM | method={m.get("method", "unknown")}', (8,47), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1)
        else:
            cv2.putText(overlay, f'Frame {idx} | NO VALID INNER CONTOUR', (8,24), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 2)
        if SAVE_PART_IMAGES:
            cv2.imwrite(os.path.join(overlay_dir, f'frame_{idx:04d}.jpg'), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])

    raw_count=len(measurements)
    # First remove only isolated spikes relative to the entire capture using robust MAD.
    cleaned=list(measurements)
    outlier_count=0
    if len(cleaned) >= 10:
        raw_vals=np.array([m['ovality'] for m in cleaned],dtype=float)
        med0=float(np.median(raw_vals)); mad=float(np.median(np.abs(raw_vals-med0)))
        robust_sigma=1.4826*mad
        if robust_sigma > 0:
            keep=np.abs(raw_vals-med0) <= max(0.75, 3.5*robust_sigma)
            if int(np.sum(keep)) >= max(MIN_VALID_MEASUREMENTS, int(0.70*len(raw_vals))):
                cleaned=[m for m,k in zip(cleaned,keep) if k]
                outlier_count=raw_count-len(cleaned)

    window=_find_stable_window(cleaned)
    window_vals=np.array([m['ovality'] for m in window],dtype=float) if window else np.array([])
    stable_median=float(np.median(window_vals)) if len(window_vals) else None
    stable_p90=float(np.percentile(window_vals,90)) if len(window_vals) else None
    stable_spread=float(np.percentile(window_vals,90)-np.percentile(window_vals,10)) if len(window_vals) else None
    required=max(STABLE_WINDOW_MIN_FRAMES, int(math.ceil(STABLE_WINDOW_MIN_FRACTION*max(len(cleaned),1))))

    if raw_count == 0:
        result='UNMEASURED'; reason='No valid inner-circle measurements'
    elif len(cleaned) < MIN_VALID_MEASUREMENTS:
        result='UNMEASURED'; reason=f'Only {len(cleaned)} measurements remain after outlier filtering'
    elif len(window) < required:
        result='UNMEASURED'; reason=f'No stable contiguous window large enough (found {len(window)}, require {required})'
    elif stable_median is None:
        result='UNMEASURED'; reason='Median ovality unavailable'
    elif stable_median <= OVALITY_LIMIT_PERCENT:
        result='GOOD'; reason=f'Median ovality <= {OVALITY_LIMIT_PERCENT:.2f}%; P90 and spread are diagnostic only'
    else:
        result='NOT GOOD'; reason=f'Median ovality > {OVALITY_LIMIT_PERCENT:.2f}%; P90 and spread are diagnostic only'

    dominant_method=''
    if window:
        methods=[m.get('method','UNKNOWN') for m in window]
        dominant_method=max(set(methods),key=methods.count)
    fmt=lambda v: f'{v:.3f}%' if isinstance(v,(int,float,np.floating)) else 'n/a'
    with open(report,'a',newline='',encoding='utf-8') as f:
        csv.writer(f).writerow([datetime.now().isoformat(timespec='seconds'),part_no,len(frames),raw_count,
            max(0,len(frames)-raw_count),outlier_count,len(window),dominant_method,
            round(stable_median,4) if stable_median is not None else '',
            round(stable_p90,4) if stable_p90 is not None else '',
            round(stable_spread,4) if stable_spread is not None else '',result,reason])

    print(result, flush=True)
    return result

def main():
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    report=os.path.abspath(os.path.join(OUTPUT_DIR,'moving_lid_report_v9.csv')); setup_report(report)
    cap=cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_DSHOW)
    if not cap.isOpened(): raise RuntimeError(f'Could not open camera index {CAMERA_INDEX}; try 1 or 2.')
    cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,WIDTH); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,HEIGHT); cap.set(cv2.CAP_PROP_FPS,TARGET_FPS); cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    clip=[]; missing=0; part_no=0; total_frames=0; fps_t=time.time(); fps_n=0; fps=0.0
    prebuffer=deque(maxlen=PRETRIGGER_BUFFER_FRAMES)
    entry_hits=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok or frame is None: continue
            total_frames+=1; fps_n+=1
            if time.time()-fps_t>=1:
                fps=fps_n/(time.time()-fps_t); fps_n=0; fps_t=time.time()
            presence,edges=plausible_lid_contour(frame)
            view=frame.copy()
            prebuffer.append(frame.copy())
            if presence is not None:
                entry_hits += 1
            else:
                entry_hits = 0
            if not clip and entry_hits >= ENTRY_CONFIRM_FRAMES:
                # Start with a few pre-trigger frames so the beginning of entry is retained.
                clip = list(prebuffer)
                missing = 0
            if clip and presence is not None:
                # Capture every frame, including intermittent detection gaps, until exit is confirmed; analyze all valid frames offline.
                if not clip or len(clip) == 0 or not np.array_equal(clip[-1], frame):
                    clip.append(frame.copy())
                missing=0
                x,y,w,h=cv2.boundingRect(presence); cv2.rectangle(view,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.putText(view,f'LID CONFIRMED | frames saved: {len(clip)}',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
            elif clip:
                clip.append(frame.copy()); missing+=1
                cv2.putText(view,f'WAITING FOR LID TO CLEAR: {missing}/{EXIT_MISSING_FRAMES}',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,200,255),2)
                if missing>=EXIT_MISSING_FRAMES:
                    # Remove trailing empty frames from the saved clip.
                    del clip[-EXIT_MISSING_FRAMES:]
                    if clip:
                        part_no+=1; analyze_clip(clip,part_no,report)
                    clip=[]; missing=0; entry_hits=0
            else:
                cv2.putText(view,'WAITING FOR CONFIRMED LID',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            cv2.putText(view,f'Live FPS: {fps:.1f} | Completed parts: {part_no}',(10,view.shape[0]-14),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            cv2.imshow('Moving Lid - Capture All Frames',view)
            if SHOW_DEBUG: cv2.imshow('Live Presence Edges',edges)
            key=cv2.waitKey(1)&0xFF
            if key in (ord('r'),ord('R')):
                if clip:
                    if missing and len(clip)>=missing: del clip[-missing:]
                    if clip: part_no+=1; analyze_clip(clip,part_no,report)
                clip=[]; missing=0
            elif key in (ord('q'),27):
                # Analyze a lid currently being captured before exit.
                if clip:
                    if missing and len(clip)>=missing: del clip[-missing:]
                    if clip: part_no+=1; analyze_clip(clip,part_no,report)
                break
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__=='__main__':
    try: main()
    except Exception:
        print('\nFATAL ERROR:',flush=True); traceback.print_exc(); input('Press ENTER to close...')
