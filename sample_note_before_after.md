# Sample note — synthetic PHI injection and de-identification

All PHI below is synthetic (seeded injection into an already de-identified public note). It demonstrates the detector; it is not real patient data.

## Before (injected)

```
PATIENT: Carolyn Jackson | DOB: 1951-09-24 | MRN: 4684531 | Phone: 901-532-1916 | Address: 537 Washington Street, Palmdale, CA 62581
2-D M-MODE: , ,1. Ms. Jackson was seen on August 13, 2020. The patient is a 95-year-old referred from Palmdale. Left atrial enlargement with left atrial diameter of 4.7 cm.,2. Normal size right and left ventricle.,3. Normal LV systolic function with left ventricular ejection fraction of 51%.,4. Normal LV diastolic function.,5. No pericardial effusion.,6. Normal morphology of aortic valve, mitral valve, tricuspid valve, and pulmonary valve.,7. PA systolic pressure is 36 mmHg.,DOPPLER: , ,1. Mild mitral and tricuspid regurgitation.,2. Trace aortic and pulmonary regurgitation. 
```

## After (redacted)

```
PATIENT: [NAME] | DOB: [DATE] | MRN: [ID] | Phone: [PHONE] | Address: [LOCATION], [LOCATION]
2-D M-MODE: , ,1. Ms. [NAME] was seen on [DATE]. The patient is a [AGE90] referred from Palmdale. Left atrial enlargement with left atrial diameter of 4.7 cm.,2. Normal size right and left ventricle.,3. Normal LV systolic function with left ventricular ejection fraction of 51%.,4. Normal LV diastolic function.,5. No pericardial effusion.,6. Normal morphology of aortic valve, mitral valve, tricuspid valve, and pulmonary valve.,7. PA systolic pressure is 36 mmHg.,DOPPLER: , ,1. Mild mitral and tricuspid regurgitation.,2. Trace aortic and pulmonary regurgitation. 
```
