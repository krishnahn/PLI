import cv2
import numpy as np


def _intersection_area(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    return 0 if x2 <= x1 or y2 <= y1 else (x2-x1)*(y2-y1)


def inside_ratio(box, roi):
    bx1, by1, bx2, by2 = box
    area=max(1,(bx2-bx1)*(by2-by1))
    return _intersection_area(box,roi)/area


def detect_lid(frame, detection_roi, min_contour_area=15000,
               expected_diameter_px=1000, diameter_tolerance=0.30,
               bright_percentile=82, morph_close_size=11,
               morph_close_iterations=2, morph_open_size=5,
               morph_open_iterations=1, min_aspect_ratio=0.82,
               max_aspect_ratio=1.18, min_lid_score=0.62):
    """Detect the bright/translucent circular lid inside the fixed ROI."""
    rx1,ry1,rx2,ry2=map(int,detection_roi)
    h,w=frame.shape[:2]
    rx1=max(0,min(w-1,rx1)); ry1=max(0,min(h-1,ry1))
    rx2=max(rx1+1,min(w,rx2)); ry2=max(ry1+1,min(h,ry2))
    roi=frame[ry1:ry2,rx1:rx2]
    if roi.size==0: return None

    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(7,7),1.5)

    threshold_value=float(np.percentile(gray,bright_percentile))
    mask=cv2.threshold(gray,threshold_value,255,cv2.THRESH_BINARY)[1]

    ck=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(morph_close_size,morph_close_size))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,ck,iterations=morph_close_iterations)

    ok=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(morph_open_size,morph_open_size))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,ok,iterations=morph_open_iterations)

    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    best=None; best_score=-1
    expected=float(expected_diameter_px)
    min_d=expected*(1-diameter_tolerance)
    max_d=expected*(1+diameter_tolerance)

    for c in contours:
        area=cv2.contourArea(c)
        if area<min_contour_area: continue
        x,y,bw,bh=cv2.boundingRect(c)
        diameter=float(max(bw,bh))
        if not(min_d<=diameter<=max_d): continue
        aspect=bw/max(float(bh),1)
        if not(min_aspect_ratio<=aspect<=max_aspect_ratio): continue

        perimeter=cv2.arcLength(c,True)
        if perimeter<=0: continue
        circularity=4*np.pi*area/(perimeter*perimeter)

        ellipse_ratio=1.0
        if len(c)>=5:
            ellipse=cv2.fitEllipse(c)
            a1,a2=ellipse[1]
            if min(a1,a2)>0: ellipse_ratio=max(a1,a2)/min(a1,a2)

        diameter_score=max(0.0,1-abs(diameter-expected)/expected/max(diameter_tolerance,1e-6))
        aspect_score=max(0.0,1-abs(1-aspect)/0.18)
        ellipse_score=max(0.0,1-max(0,ellipse_ratio-1)/0.20)
        circularity_score=min(1.0,max(0.0,circularity/0.75))
        score=(0.35*diameter_score+0.25*aspect_score+
               0.20*ellipse_score+0.20*circularity_score)

        if score<min_lid_score: continue

        bbox=(x+rx1,y+ry1,x+bw+rx1,y+bh+ry1)
        best_candidate={
            "bbox":bbox,
            "center":(int(x+bw/2+rx1),int(y+bh/2+ry1)),
            "radius":int(max(bw,bh)/2),
            "diameter":int(diameter),
            "inside_ratio":inside_ratio(bbox,detection_roi),
            "score":float(score),
            "aspect_ratio":float(aspect),
            "ellipse_ratio":float(ellipse_ratio),
            "circularity":float(circularity),
            "threshold":threshold_value,
            "mask":mask,
        }
        if score>best_score:
            best_score=score; best=best_candidate
    return best


def is_triggered(detection, trigger_roi, min_inside_ratio=1.0,
                 edge_clearance_px=10):
    if detection is None: return False
    bx1,by1,bx2,by2=detection["bbox"]
    rx1,ry1,rx2,ry2=trigger_roi
    c=max(0,int(edge_clearance_px))
    return (bx1>rx1+c and by1>ry1+c and
            bx2<rx2-c and by2<ry2-c)
