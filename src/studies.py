import random
from collections import defaultdict, Counter
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import combinations

import numpy as np
import pandas as pd
from tqdm import tqdm

from cldf_repo import CLDFRepository
from clustering import neighbor_joining
from clustering.clustering import run_infomap_clustering
from config import CONFIG
from data_structures import guide_tree
from data_structures.models import WordForm, WordTuple
from data_structures.profile import Profile
from learning import run_optimization_suite
from msa import match_evaluator, language_tree
from msa.language_tree import build_lexstat_matrices, build_language_distance_matrix


def _prepare_language_pair_work(
        cldf_repo: CLDFRepository,
        seed: int = 101
) -> tuple[int, Iterator[tuple[list[tuple[WordTuple, WordTuple]], list[WordForm]]]]:
    words_by_language: dict[str, list[WordTuple]] = defaultdict(list)
    for word in cldf_repo.get_word_tuples():
        words_by_language[word.language].append(word)

    language_names = cldf_repo.get_all_language_names()
    words_by_concept = {
        language: {word.concept: word for word in words_by_language[language]}
        for language in language_names
    }
    language_ids = {name: cldf_repo.find_language_id(name) for name in language_names}
    eligible_language_pairs: list[tuple[str, str]] = []
    for lang1_name, lang2_name in combinations(language_names, 2):
        if not language_ids[lang1_name] or not language_ids[lang2_name]:
            continue

        shared_concepts = words_by_concept[lang1_name].keys() & words_by_concept[lang2_name].keys()
        if shared_concepts:
            eligible_language_pairs.append((lang1_name, lang2_name))

    return len(eligible_language_pairs), _iter_language_pair_work(
        words_by_language, words_by_concept, eligible_language_pairs, seed)


def _iter_language_pair_work(
        words_by_language: dict[str, list[WordTuple]],
        words_by_concept: dict[str, dict[str, WordTuple]],
        eligible_language_pairs: list[tuple[str, str]],
        random_state: int = 101
) -> Iterator[tuple[list[tuple[WordTuple, WordTuple]], list[WordForm]]]:
    count = 0
    for lang1_name, lang2_name in eligible_language_pairs:
        words1_by_concept = words_by_concept[lang1_name]
        words2_by_concept = words_by_concept[lang2_name]
        shared_concepts = words1_by_concept.keys() & words2_by_concept.keys()
        word_pairs = [
            (words1_by_concept[concept], words2_by_concept[concept])
            for concept in shared_concepts
        ]

        rng = random.Random(random_state + count)
        count += 1

        if len(word_pairs) > 200:
            word_pairs = rng.sample(word_pairs, 200)
        candidate_forms = [word.form for word in words_by_language[lang2_name]]
        yield word_pairs, candidate_forms


def _score_language_pair(word_pairs: list[tuple[WordTuple, WordTuple]],
                         candidate_forms: list[WordForm]) -> tuple[int, int]:
    matches = 0
    comparisons = 0

    for word1, word2 in word_pairs:
        best_match, _, _, _, _ = match_evaluator.find_best_match(
            word1.form, candidate_forms, lang_a=word1.language, lang_b=word2.language)
        if best_match == word2.form:
            matches += 1
        comparisons += 1

    return matches, comparisons


def get_simple_alignment_success_rate(cldf_repo: CLDFRepository, seed: int = 101) -> None | float:
    word_matches = 0
    comparisons = 0
    max_workers = CONFIG["alignment"]["mt_workers"]
    eligible_pair_count, work_items = _prepare_language_pair_work(cldf_repo, seed)
    if eligible_pair_count == 0:
        return None

    with tqdm(total=eligible_pair_count, desc="Matching language pairs") as progress_bar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            pending_futures = set()

            for _ in range(max_workers):
                try:
                    word_pairs, candidate_forms = next(work_items)
                except StopIteration:
                    break
                pending_futures.add(executor.submit(_score_language_pair, word_pairs, candidate_forms))

            while pending_futures:
                completed_futures, pending_futures = wait(
                    pending_futures, return_when=FIRST_COMPLETED)
                for future in completed_futures:
                    pair_matches, pair_comparisons = future.result()
                    word_matches += pair_matches
                    comparisons += pair_comparisons
                    progress_bar.update(1)

                    try:
                        word_pairs, candidate_forms = next(work_items)
                    except StopIteration:
                        continue
                    pending_futures.add(executor.submit(_score_language_pair, word_pairs, candidate_forms))


    if comparisons == 0:
        return None

    print(f"{word_matches} / {comparisons}")
    print (word_matches / comparisons)


def run_full_clust_learn_set (
        cldf: CLDFRepository,
        output_csv_path: str = "clustering_evaluation_results.csv",
        n_trials: int = 50,
        sample_ratio: float = 0.2,
        seed: int = 101
) -> pd.DataFrame:
    sequences_sample = cldf.get_word_tuples(sample_ratio=sample_ratio, seed=seed)

    algos_to_test = [
        'hdbscan',
        'dynamic_tree',
        'infomap',
        'kmedoids',
        'affinity_propagation'
    ]
    modes_to_test = ['alignment', 'clustering', 'joint']

    print(f"starting evaluation on {len(sequences_sample)} sequences.")
    print(f"algorithms: {algos_to_test}")
    print(f"modes: {modes_to_test}")
    print(f"trials per combination: {n_trials}")
    print("-" * 50)

    # execute all combinations using the optimization suite
    results_df = run_optimization_suite(
        sequences=sequences_sample,
        algorithms=algos_to_test,
        modes=modes_to_test,
        n_trials=n_trials,
        seed=seed
    )

    results_df = results_df.sort_values(by=['algorithm', 'mode'])
    results_df.to_csv(output_csv_path, index=False)

    print("-" * 50)
    print(f"evaluation finished. results saved to: {output_csv_path}\n")

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)
    print(results_df.to_string(index=False))

    return results_df

def test_tree_stability(cldf: CLDFRepository, print_tree: bool = False, trials: int = 500):
    lexstat_model = build_lexstat_matrices(cldf, True, True)

    lang_dist = build_language_distance_matrix(
        cldf, lexstat_model, False,True, False
    )

    reference_tree = neighbor_joining.build_tree_nj(lang_dist)

    if print_tree:
        print(reference_tree)

    bootstrap_results = []
    bootstrap_trees = []

    for trial in range(trials):

        print(f"Trial {trial}")

        bootstrap_lang_dist = build_language_distance_matrix(
            cldf, lexstat_model, True, True, True, random_state=101+trial
        )
        bootstrap_tree = neighbor_joining.build_tree_nj(bootstrap_lang_dist)

        bootstrap_results.append(reference_tree.compare(bootstrap_tree))
        bootstrap_trees.append(bootstrap_tree)


    values = np.asarray(bootstrap_results, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid RF values found.")

    identical_trees = np.count_nonzero(
        np.isclose(values, 0.0)
    )

    metrics = {
        "Mean": np.mean(values),
        "Median": np.median(values),
        "Standard deviation": np.std(values, ddof=1),
        "Top 2.5%": np.quantile(values, 0.025),
        "Top 97.5%": np.quantile(values, 0.975),
        "Identical Trees": identical_trees,
        "Identical Trees Share": identical_trees / len(values)
    }

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    split_results = guide_tree.TreeNode.calculate_split_support(
        reference_tree,
        bootstrap_trees,
    )

    print(split_results.to_string(index=False))

def find_sound_equivalences(cldf: CLDFRepository):

    concepts = cldf.get_usable_concepts()

    profiles, _, operation_counts = language_tree.build(cldf, concepts, True, True, collect_operation_counts=True)

    sound_ratio = _analyze_sound_matches(profiles)
    print(sound_ratio.to_string(index=False))
    _print_top_matches(sound_ratio, 100)

    # Alignment operation frequency

    total_operation_counts = Counter()
    for counts in operation_counts.values():
        total_operation_counts.update(counts)

    rows = []
    for operation in ["Match", "Insertion", "Deletion", "Contraction", "Expansion", "Metathesis"]:
        count = int(total_operation_counts.get(operation, 0))
        rows.append((operation, count))
    rows.append(("Gap", int(total_operation_counts.get("Insertion", 0) + total_operation_counts.get("Deletion", 0))))
    rows.append(("Length-variation", int(total_operation_counts.get("Contraction", 0) + total_operation_counts.get("Expansion", 0))))

    operation_df = pd.DataFrame(rows, columns=["operation", "count"])
    print()
    print("Alignment operation usage across all compared concepts:")
    print(operation_df.to_string(index=False))

def _analyze_sound_matches(profiles: list[Profile]):

    sound_matches = defaultdict(Counter)
    max_possible_matches = Counter()

    for profile in profiles:
        for column in profile.get_columns():

            sounds = [
                sound for sound in column.values()
                if sound not in {"-", " "}
            ]

            sound_counts = Counter(sounds)
            total_sounds = len(sounds)

            for sound_a, count_a in sound_counts.items():

                max_possible_matches[sound_a] += count_a * (total_sounds - 1)

                for sound_b, count_b in sound_counts.items():

                    if sound_a == sound_b:
                        amount = count_a * (count_a - 1)
                    else:
                        amount = count_a * count_b

                    sound_matches[sound_a][sound_b] += amount

    all_sounds = sorted(sound_matches.keys())

    matches = pd.DataFrame(
        [
            [sound_matches[a][b] for b in all_sounds]
            for a in all_sounds
        ],
        index=all_sounds,
        columns=all_sounds,
        dtype=int
    )

    maximum = pd.Series(max_possible_matches, dtype=int)

    return matches.div(maximum, axis=0).fillna(0)

def _print_top_matches(sound_matches, top_n: int = 100):
    top = (
        sound_matches.stack()
        .nlargest(top_n)
        .rename_axis(["row", "col"])
        .reset_index(name="value")
    )

    print(top.to_string(index=False))


def get_language_similarity(
    cldf: CLDFRepository,
    dist_threshold: float = 0.5,
    top_n: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    words_by_concept = cldf.get_words_grouped_by_concept()

    scored_languages = set()
    for words in words_by_concept.values():
        for word in words:
            scored_languages.add(word.language)

    all_languages = sorted(scored_languages)
    shared = pd.DataFrame(0, index=all_languages, columns=all_languages, dtype=int)
    cooccurrence = pd.DataFrame(0, index=all_languages, columns=all_languages, dtype=int)

    concept_items = list(words_by_concept.items())
    for concept, words in tqdm(concept_items, desc="Scoring concept clusters"):
        if len(words) == 0:
            continue

        df_matrix = match_evaluator.match_every_to_distance(words)
        if len(df_matrix) <= 1:
            clustered = df_matrix.index.to_frame(index=False)
            clustered["Cluster_ID"] = 0
        else:
            clustered = run_infomap_clustering(df_matrix, dist_threshold=dist_threshold)

        labels_by_language = {}
        for language, cluster_id in zip(clustered["Language"], clustered["Cluster_ID"]):
            language_name = str(language)
            cluster_value = int(cluster_id)
            if cluster_value == -1:
                continue
            if language_name not in labels_by_language:
                labels_by_language[language_name] = set()
            labels_by_language[language_name].add(cluster_value)

        present_languages = []
        for word in words:
            language_name = str(word.language)
            if language_name not in present_languages:
                present_languages.append(language_name)
        present_languages.sort()

        for i, lang_i in enumerate(present_languages):
            cooccurrence.loc[lang_i, lang_i] += 1
            shared.loc[lang_i, lang_i] += 1

            if lang_i in labels_by_language:
                labels_i = labels_by_language[lang_i]
            else:
                labels_i = set()

            for lang_j in present_languages[i + 1:]:
                cooccurrence.loc[lang_i, lang_j] += 1
                cooccurrence.loc[lang_j, lang_i] += 1

                if lang_j in labels_by_language:
                    labels_j = labels_by_language[lang_j]
                else:
                    labels_j = set()

                if len(labels_i) > 0 and len(labels_j) > 0:
                    if not labels_i.isdisjoint(labels_j):
                        shared.loc[lang_i, lang_j] += 1
                        shared.loc[lang_j, lang_i] += 1

    similarity = pd.DataFrame(0.0, index=all_languages, columns=all_languages, dtype=float)
    for lang_i in all_languages:
        for lang_j in all_languages:
            count = cooccurrence.loc[lang_i, lang_j]
            if count > 0:
                similarity.loc[lang_i, lang_j] = shared.loc[lang_i, lang_j] / count
            else:
                similarity.loc[lang_i, lang_j] = 0.0
    for i in range(len(all_languages)):
        similarity.iat[i, i] = 1.0

    distance = 1.0 - similarity
    for i in range(len(all_languages)):
        distance.iat[i, i] = 0.0

    print("Full language distance matrix (1 - shared-cluster ratio):")
    print(distance.round(4).to_string())
    print()

    pairs = []
    for i, lang_i in enumerate(all_languages):
        for lang_j in all_languages[i + 1:]:
            pair = {
                "language_a": lang_i,
                "language_b": lang_j,
                "similarity": float(similarity.loc[lang_i, lang_j]),
                "distance": float(distance.loc[lang_i, lang_j]),
                "shared_concepts": int(shared.loc[lang_i, lang_j]),
                "cooccurring_concepts": int(cooccurrence.loc[lang_i, lang_j]),
            }
            pairs.append(pair)

    top_pairs = pd.DataFrame(pairs)
    if len(top_pairs) > 0:
        top_pairs = top_pairs.sort_values(
            by=["similarity", "cooccurring_concepts", "language_a", "language_b"],
            ascending=[False, False, True, True],
        )
        top_pairs = top_pairs.head(top_n).reset_index(drop=True)

    print("Top " + str(len(top_pairs)) + " most similar language pairs:")
    if len(top_pairs) > 0:
        print(top_pairs.round(4).to_string(index=False))
    else:
        print("No language pairs found.")

    return distance, top_pairs

