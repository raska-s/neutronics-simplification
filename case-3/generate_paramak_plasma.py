"""Generate the Case 3 plasma volume (forward source region) as a STEP file.

Dimensions are in mm (scaled by 0.1 to cm in Cubit): major radius 100 cm,
minor radius 55 cm, elongation 2.9, triangularity 0.625.
"""
import paramak
import cadquery as cq

plasma = paramak.plasma_simplified(
    major_radius         = 1000.0,
    minor_radius         = 550.0,
    elongation           = 2.9,
    triangularity        = 0.625,
    vertical_displacement= 0.0,
    rotation_angle       = 360,
    name                 = 'plasma',
)

cq.exporters.export(plasma, 'step/plasma.step', exportType='STEP')
print("done")