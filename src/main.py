import os
from pathlib import Path

import pycldf

import studies
from src import cldf_repo

project_root = Path(__file__).resolve().parent.parent
lang_dir = os.path.join(project_root, "languages")

def main():

    ds_blumpanotacana = pycldf.Dataset.from_metadata("./languages/blumpanotacana/cldf/cldf-metadata.json")
    ds_northperu = pycldf.Dataset.from_metadata("./languages/northperulex/cldf/cldf-metadata.json")

    cldf_blumpanotacana = cldf_repo.CLDFRepository(ds_blumpanotacana)
    cldf_northperu = cldf_repo.CLDFRepository(ds_northperu, min_concept_coverage=0.6)

    #studies.get_simple_alignment_success_rate(cldf_blumpanotacana)
    studies.run_full_clust_learn_set(cldf_blumpanotacana, output_csv_path="clustering_blumpanotacana.csv")
    studies.get_language_similarity(cldf_blumpanotacana)
    #studies.test_tree_stability(cldf_blumpanotacana, print_tree=True)
    #studies.find_sound_equivalences(cldf_blumpanotacana)

    studies.get_simple_alignment_success_rate(cldf_northperu)
    studies.run_full_clust_learn_set(cldf_northperu, output_csv_path="clustering_northperu.csv")
    studies.get_language_similarity(cldf_northperu)
    studies.test_tree_stability(cldf_northperu, print_tree=True)
    studies.find_sound_equivalences(cldf_northperu)

if __name__ == "__main__":
    main()