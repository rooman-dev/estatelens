"""Turn Places365 validation photos into extra SceneSense data (same folder format as data/ade_subset).

    python -m models.prepare_places data/datasets/places365

The folder must hold the two files from http://data.csail.mit.edu/places/places365/:
filelist_places365-standard.tar (category names and labels) and val_256.tar (photos).
It writes prepared/<image id>.jpg and prepared/places.txt ("image_id category split").

Only the categories in CATEGORIES are used. Their names are written the way ADE20K
writes them (apartment_building/outdoor -> apartment_building_outdoor), so
models/train_scenesense.py labels both datasets with the same rules. Each category has
100 photos; a seeded shuffle puts 70 in "train" and 30 in "test". Test photos are never
used for training or for any choice, only for scoring at the end.

Places365 is for research / non-commercial use (Zhou et al., TPAMI 2017), like ADE20K.
"""

import argparse
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

TRAIN_PER_CATEGORY = 70        # of the 100 validation photos per category; the other 30 are the test set

# Interiors: the rooms a property shoot shows, plus other indoor spaces so "interior" is not just "room".
INTERIORS = """kitchen bathroom bedroom living_room dining_room corridor childs_room nursery home_office
office staircase attic basement closet utility_room lobby playroom waiting_room conference_room classroom
bedchamber television_room dorm_room hotel_room shower pantry dressing_room storage_room
recreation_room home_theater wet_bar garage/indoor""".split()

# Exteriors: houses and what is around them, plus streets and buildings (ADE20K had those too).
EXTERIORS = """house mansion building_facade apartment_building/outdoor residential_neighborhood patio
yard driveway courtyard lawn formal_garden vegetable_garden swimming_pool/outdoor porch balcony/exterior
roof_garden gazebo/exterior cottage chalet beach_house manufactured_home garage/outdoor street alley
office_building skyscraper village plaza park castle hotel/outdoor botanical_garden""".split()

CATEGORIES = INTERIORS + EXTERIORS


def ade_name(places_name):
    """'/a/apartment_building/outdoor' or 'apartment_building/outdoor' -> 'apartment_building_outdoor'."""
    parts = places_name.strip("/").split("/")
    if len(parts) > 1 and len(parts[0]) == 1:      # drop the leading letter folder
        parts = parts[1:]
    return "_".join(parts)


def read_member(tar, name):
    for member in tar.getmembers():
        if member.isfile() and Path(member.name).name == name:
            return tar.extractfile(member).read().decode()
    raise FileNotFoundError(f"{name} not in {tar.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    out = args.folder / "prepared"
    out.mkdir(exist_ok=True)

    with tarfile.open(args.folder / "filelist_places365-standard.tar") as tar:
        categories = read_member(tar, "categories_places365.txt")
        val_list = read_member(tar, "places365_val.txt")
    index_of = {ade_name(line.split()[0]): int(line.split()[1]) for line in categories.splitlines() if line.strip()}
    missing = [c for c in CATEGORIES if ade_name(c) not in index_of]
    if missing:
        raise SystemExit(f"not Places365 categories: {missing}")
    wanted = {index_of[ade_name(c)]: ade_name(c) for c in CATEGORIES}

    photos = defaultdict(list)                     # category -> file names
    for line in val_list.splitlines():
        name, label = line.split()
        if int(label) in wanted:
            photos[wanted[int(label)]].append(name)
    rng = np.random.default_rng(0)
    split_of = {}
    for category, names in sorted(photos.items()):
        names = sorted(names)
        order = rng.permutation(len(names))
        for rank, i in enumerate(order):
            split_of[names[i]] = (category, "train" if rank < TRAIN_PER_CATEGORY else "test")

    # Read members one by one and write them under our own names: nothing in the archive
    # chooses where a file goes on disk.
    written, unreadable = 0, []
    with tarfile.open(args.folder / "val_256.tar") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in split_of:
                continue
            data = tar.extractfile(member).read()
            if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
                unreadable.append(name)
                continue
            (out / name).write_bytes(data)
            written += 1

    lines = [f"{Path(n).stem} {c} {s}" for n, (c, s) in sorted(split_of.items()) if (out / n).exists()]
    (out / "places.txt").write_text("\n".join(lines) + "\n")
    count = defaultdict(int)
    for line in lines:
        count[line.split()[2]] += 1
    print(f"{len(CATEGORIES)} categories, {written} photos written ({dict(count)}); unreadable: {unreadable}")


if __name__ == "__main__":
    main()
