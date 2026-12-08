# Plastic Lid Inspection - ROI Trigger Architecture

## Final inspection concept

The system does NOT use an exact lid center coordinate as the trigger.

It uses a fixed **Inspection/Trigger ROI**.

### Production sequence

```text
Continuous Camera
       |
       v
Detection ROI
       |
       v
Detect lid
       |
       v
Is lid sufficiently inside trigger ROI?
       |
       +---- NO ---> Ignore
       |
      YES
       |
       v
Freeze ONE inspection frame
       |
       +----------------------+
       |                      |
       v                      v
FRONT/BACK model        Classical ovality CV
       |                      |
       +----------+-----------+
                  |
                  v
             Final decision
                  |
       FRONT + good circle = GOOD
       Everything else     = DEFECT
                  |
                  v
       Wait until lid leaves ROI
                  |
                  v
          Ready for next lid
```

## Dataset capture

For now the lid can remain stationary.

Run:

```bat
cd C:\Users\ADMIN\Desktop\plastic_lid_inspection\capture
python capture_dataset_roi.py
```

Controls:

- `F` = FRONT
- `B` = BACK
- `A` = automatically save ONE image
- `S` = manual save
- `C` = clear duplicate memory
- `Q` / `ESC` = exit

Put the stationary lid inside the blue ROI.

When it is sufficiently inside, the ROI becomes green and the status becomes:

`ROI TRIGGER READY`

Press `A`.

Only one image is saved, and AUTO turns off.

## Dataset locations

```text
dataset/raw/front/
dataset/raw/back/
```

## Production inspection

Run:

```bat
cd C:\Users\ADMIN\Desktop\plastic_lid_inspection
python inspection/production_inspection.py
```

The production state machine guarantees:

```text
WAIT_FOR_LID
    -> INSPECT ONCE
    -> RESULT
    -> WAIT_FOR_LID_LEAVE
    -> WAIT_FOR_LID
```

Therefore the same physical lid is not inspected repeatedly while it remains in the ROI.

## Important

`models/front_back/front_back.onnx` is intentionally not included because the model must be trained from your collected dataset.

This repository contains source code, documentation, and configuration only. Local datasets, inspection logs, generated reports, archives, and trained model weights are excluded; collect or train those assets locally before running the full inspection pipeline.

The ovality thresholds in `config.py` are starting values only. They must be calibrated using real good and defective lids.


## Display size

The camera continues to capture at 1920x1080 and saved images remain full resolution.
Only the live OpenCV preview is resized to 1280x720.


## Strict ROI containment

The trigger ROI is now larger:

```text
(20, 20) ---------------------------- (1900, 20)
   |                                      |
   |          COMPLETE LID REQUIRED       |
   |                                      |
(20, 1060) -------------------------- (1900, 1060)
```

The lid is triggered only when its complete detected bounding box is
inside the ROI and has at least 10 pixels of clearance from every ROI
boundary.

A lid that touches or crosses the ROI line is NOT considered inside.

The ROI is still defined on the original 1920x1080 camera frame.
The preview remains 1280x720.


## First-time ROI setup

The ROI is no longer hard-coded.

On the first run, the program opens an ROI selection window.

1. Drag a rectangle around the COMPLETE lid.
2. Leave a visible safety margin between the lid and the ROI boundary.
3. Press ENTER or SPACE to accept.
4. The ROI is saved as:

```text
roi_config.json
```

Every later run automatically loads the same ROI.

### Redraw ROI

Press:

```text
R
```

to redraw and replace the saved ROI.

### Trigger rule

The detected lid must be completely inside the fixed ROI and must not
touch the ROI boundary. A 10-pixel clearance is required.

The ROI is defined on the original 1920x1080 frame. The preview remains
1280x720 and saved dataset images remain 1920x1080.


## V6 detector

The detector now uses adaptive brightness segmentation and shape validation for the translucent plastic lid. It does not depend on an exact center coordinate or generic random contours.

ROI remains manually drawn on first run with the mouse and locked in `roi_config.json`. Press `R` to redraw it.


## Single-ROI UI

Only the manually drawn fixed inspection ROI is displayed.
The detected lid bounding box is hidden from the live UI.
The detector still runs internally and controls the trigger.


## Automatic ROI margin

The manually drawn ROI is automatically expanded by 30 pixels on all four sides before it is saved. Change `ROI_DRAW_MARGIN_PX` in `config.py` if required. Press `R` to redraw.


## OpenCV 4.11 compatibility fix

ROI selection now uses positional arguments for `cv2.selectROI`,
which avoids the OpenCV 4.11 keyword/positional argument conflict.


## V10 ROI selector

ROI selection no longer uses `cv2.selectROI()` at all.

A custom mouse-based selector is used instead, so it is independent of
the OpenCV 4.11 `selectROI` Python binding issue.

The ROI is drawn on a 1280x720 preview and automatically converted back
to the original 1920x1080 camera coordinates. A 30-pixel margin is added
in original-image pixels before saving.


## V11 ROI window fix

The ROI selector now uses a fixed internal string window name:
`ROI SETUP - DRAW WITH MOUSE`.

This prevents OpenCV `winname` type errors.
