# make_demo.py
# Makes the MADE-UP patients for the online demo (folder demo/).
#
# Real patient scans never go on GitHub, so the online app needs something else to show.
# These brains are drawn with maths only (ellipsoids + random noise). Nothing in them is
# copied from a patient. Then our REAL trained model analyses them, like any uploaded scan.
# Because we drew the tumours ourselves, we know the true answer for every pixel.
# These scans are only for trying the app. They say nothing about how good the model is.
#
# Run:  python make_demo.py

import os
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import gaussian_filter, binary_dilation, zoom
from skimage.measure import label
from skimage.transform import resize

from analyse_upload import analyse, load_models, settings, change_call

DEMO_FOLDER = "demo"
SHAPE = (256, 256, 220)      # left-right, back-front, down-up
SLICE_MM = 0.6               # mm between slices (across a slice: 1 mm per pixel), like the study scans

# Each tumour: centre in mm from the middle of the brain (right, front, up), then its
# radius in mm on scan 1, 2, 3. Radius 0 = not there on that scan.
# "knots" are harmless bright knots of blood vessel. They are NOT tumours: they are there to
# fool the model, so there is something wrong to remove in the doctor review.
PATIENTS = {
    "DEMO01": {"ages": [58.0, 58.2, 58.5],
               "tumours": [[(-32, 28, 22), (6, 7.5, 9.5)], [(30, -38, 10), (4, 5, 6)], [(24, 38, 26), (0, 0, 4)]],
               "knots": [[(42, 8, 14), 2.5]]},
    "DEMO02": {"ages": [64.0, 64.3],
               "tumours": [[(35, 15, 25), (9, 5.5)], [(-28, -40, 18), (6.5, 4)], [(-20, 30, 36), (4, 0)]],
               "knots": [[(-44, 5, 6), 3], [(25, 45, 5), 2.5]]},
    "DEMO03": {"ages": [47.0, 47.2],
               "tumours": [[(-38, -10, 15), (7.5, 7.5)], [(22, -45, 24), (5, 5)]],
               "knots": [[(40, 20, 5), 2.5]]},
}


def noise(random, size):
    # Smooth random hills and valleys, about "size" mm wide (made at half size, which is much faster)
    half = [n // 2 for n in SHAPE]
    field = gaussian_filter(random.normal(size=half).astype(np.float32), (size / 2, size / 2, size / 2 / SLICE_MM))
    return zoom(field / field.std(), 2, order=1)


def ellipsoid(x, y, z, centre, radii):
    # Smaller than 1 = inside
    return np.sqrt(((x - centre[0]) / radii[0]) ** 2 + ((y - centre[1]) / radii[1]) ** 2 + ((z - centre[2]) / radii[2]) ** 2)


def draw_scan(patient_number, scan_index, tumours, knots=()):
    # The same patient always gets the same brain (same random seed), only the tumours change
    random = np.random.default_rng(patient_number)
    x, y, z = np.meshgrid(*[np.arange(n, dtype=np.float32) - n / 2 for n in SHAPE], indexing="ij")
    z = z * SLICE_MM
    depth = ellipsoid(x, y, z, (0, 0, 0), (63, 77, 58)) + 0.012 * noise(random, 6)
    brain = depth < 1

    # Grey matter outside, slightly brighter white matter inside, dark folds near the surface
    scan = np.where(depth + 0.05 * noise(random, 4) < 0.80, 0.43, 0.36).astype(np.float32)
    folds = np.exp(-(noise(random, 3.2) / 0.20) ** 2)
    scan -= 0.26 * folds * np.clip((depth - 0.62) / 0.2, 0, 1)
    scan -= 0.25 * np.exp(-(x / 1.3) ** 2) * (np.abs(y) + z * 0.6 > 38)                # gap between the two halves
    for side in (-1, 1):                                                                # fluid-filled ventricles
        scan[ellipsoid(x - side * (y * 0.12), y, z, (side * 11, 0, 8), (6, 30, 10)) < 1] = 0.10
    scan += 0.015 * noise(random, 10) + 0.02 * noise(random, 1.5)

    # The big bright vein along the middle of the back and top
    scan[(np.abs(x) < 4.5) & (y + z * 0.8 < 20) & (depth > 0.90)] = 0.95
    scan = gaussian_filter(scan, (0.7, 0.7, 1.0))

    truth = np.zeros(SHAPE, dtype=bool)
    bumpy, speckle = noise(random, 3), noise(random, 2)
    for centre, radii in tumours:
        radius = radii[scan_index]
        if radius == 0:
            continue
        distance = ellipsoid(x, y, z, centre, (radius, radius * 1.1, radius * 0.95)) + 0.07 * bumpy
        glow = np.exp(-np.clip(distance - 1, 0, None) * radius / 9)
        scan -= 0.10 * glow * (distance > 1)                                            # darker swelling around it
        inside = distance < 1
        scan[inside] = (0.62 + 0.06 * speckle)[inside]
        if radius > 7:
            scan[distance < 0.55] = 0.30                                                # big tumours: dead centre
        truth |= inside
    for centre, radius in knots:
        scan[ellipsoid(x, y, z, centre, (radius, radius * 1.2, radius)) + 0.07 * bumpy < 1] = 0.62
    scan = gaussian_filter(scan, (0.8, 0.8, 1.2))
    scan += np.random.default_rng(100 * patient_number + scan_index).normal(0, 0.015, SHAPE)
    scan = np.where(brain, np.clip(scan, 0.02, 1.2), 0)
    return (scan * 1000).astype(np.int16), truth & brain


def count_new(this_mask, other_mask):
    # Tumours in this scan with nothing at that place (2 voxels gap allowed) in the other scan, as in compare.py
    tumour_map = label(this_mask)
    near_other = binary_dilation(other_mask, iterations=2)
    return sum(not near_other[tumour_map == n].any() for n in range(1, tumour_map.max() + 1))


def make_ct(path):
    # A box of made-up CT values (air = -1000), to show that the app refuses CT scans
    ct = np.full((80, 80, 60), -1000, dtype=np.int16)
    ct[20:60, 20:60, 10:50] = 40
    nib.save(nib.Nifti1Image(ct, np.diag([3, 3, 3, 1])), path)


def main():
    for folder in ("scans", "raw", "tables"):
        os.makedirs(os.path.join(DEMO_FOLDER, folder), exist_ok=True)
    models = load_models()
    _, _, threshold, _ = settings()
    volumes, tumour_tables, changes, ages = [], [], [], []
    for number, (patient, plan) in enumerate(PATIENTS.items(), start=1):
        earlier = None
        for i, age in enumerate(plan["ages"]):
            scan_id = patient + "_0" + str(i + 1)
            scan, truth = draw_scan(number, i, plan["tumours"], plan["knots"])
            path = os.path.join(DEMO_FOLDER, "raw", scan_id + "-t1c.nii.gz")
            nib.save(nib.Nifti1Image(scan, np.diag([1, 1, SLICE_MM, 1])), path)
            with open(path, "rb") as file:
                result = analyse(file.read(), os.path.basename(path), *models)

            # The true tumours, cut and turned the same way as the slices
            expert = np.stack([np.rot90(resize(truth[:, :, k].astype(float), (256, 256), order=0)) > 0.5
                               for k in result["numbers"]])
            np.savez_compressed(os.path.join(DEMO_FOLDER, "scans", scan_id + ".npz"), images=result["images"],
                                experts=expert, ours=result["mask"], numbers=result["numbers"], mm=result["mm"])
            table = result["tumours"].copy()
            table.insert(0, "scan", scan_id)
            tumour_tables.append(table)
            expert_cm3 = round(truth.sum() * SLICE_MM / 1000, 3)
            radii = [r[i] for _, r in plan["tumours"] if r[i] > 0]
            volumes.append({"scan": scan_id, "our_count": result["count"], "expert_count": len(radii),
                            "our_measurable": result["measurable"], "expert_measurable": sum(r >= 5 for r in radii),
                            "our_cm3": result["total_cm3"], "expert_cm3": expert_cm3})
            ages.append({"patient": patient, "age": age})
            print(scan_id, "| true", len(radii), "tumours", expert_cm3, "cm3 | model", result["count"],
                  "tumours", result["total_cm3"], "cm3", flush=True)

            # The same slices are kept on every scan of a patient, so the masks can be compared directly
            if earlier is not None:
                call, change = change_call(earlier["our"], result["total_cm3"], threshold)
                true_call, true_change = change_call(earlier["expert"], expert_cm3, threshold)
                changes.append({"patient": patient, "from_scan": earlier["scan"], "to_scan": scan_id,
                                "months": round((age - earlier["age"]) * 12, 1),
                                "our_from_cm3": earlier["our"], "our_to_cm3": result["total_cm3"],
                                "our_change_pct": round(change, 1), "our_call": call,
                                "new_tumours": count_new(result["mask"], earlier["mask"]),
                                "gone_tumours": count_new(earlier["mask"], result["mask"]),
                                "expert_from_cm3": earlier["expert"], "expert_to_cm3": expert_cm3,
                                "expert_change_pct": round(true_change, 1), "expert_call": true_call,
                                "agree": call == true_call, "note": ""})
            earlier = {"scan": scan_id, "age": age, "our": result["total_cm3"], "expert": expert_cm3,
                       "mask": result["mask"]}

    tables = os.path.join(DEMO_FOLDER, "tables")
    pd.DataFrame(volumes).to_csv(os.path.join(tables, "volumes_model.csv"), index=False)
    pd.DataFrame(changes).to_csv(os.path.join(tables, "changes_model.csv"), index=False)
    pd.DataFrame(ages).to_csv(os.path.join(tables, "ages.csv"), index=False)
    all_tumours = pd.concat(tumour_tables)
    all_tumours.drop(columns="confidence").to_csv(os.path.join(tables, "tumours_model.csv"), index=False)
    all_tumours[["scan", "tumour", "confidence"]].to_csv(os.path.join(tables, "tumour_confidence.csv"), index=False)
    make_ct(os.path.join(DEMO_FOLDER, "raw", "made_up_ct.nii.gz"))


if __name__ == "__main__":
    main()
