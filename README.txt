PLASTIC LID INSPECTION
STATIONARY DATASET CAPTURE V3

This version fixes the Python import/path problem.

Project structure:

plastic_lid_inspection/
    config.py
    capture/
        capture_dataset_stationary.py
    camera/
        camera_stream.py
    dataset/
        raw/
            front/
            back/

IMPORTANT:
The script can be launched from the capture folder:

    cd C:\Users\ADMIN\Desktop\plastic_lid_inspection\capture
    python capture_dataset_stationary.py

The script automatically finds the project root.

DATASET PROCEDURE:

1. Place a FRONT lid under the camera.
2. Keep it stationary.
3. Center it under the white cross.
4. Press F.
5. Press A.
6. ONE image is saved.
7. Replace with another physical lid.
8. Press A again.
9. Repeat.

For BACK:

1. Place a BACK lid.
2. Press B.
3. Press A.
4. ONE image is saved.
5. Repeat with different physical lids.

Do not collect hundreds of images from the same physical lid.

The camera reader and JPEG writer are separate threads.
JPEG saving therefore does not block camera acquisition.

Dataset location:

plastic_lid_inspection\dataset\raw\front
plastic_lid_inspection\dataset\raw\back
