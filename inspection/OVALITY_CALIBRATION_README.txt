OVALITY CALIBRATION - NEXT STEP

1. Copy the "inspection" folder files into:
   C:\Users\ADMIN\Desktop\plastic_lid_inspection\inspection\

2. Run from project root:
   python inspection\ovality_calibration.py

3. Put a known-good lid completely inside the existing fixed ROI.

4. Press SPACE once per good lid to save a measurement.

5. Collect 20-30 good lids first.

6. CSV is saved to:
   calibration\ovality\good_lids.csv

Do not set final GOOD/DEFECT limits yet.
After collecting good samples, add known defective/oval samples and
calibrate the normalized thresholds.
