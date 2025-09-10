#!/usr/bin/env python
"""
Algorithms for genus calculation of an embedding of a traceable graph.
The graph is represented as a set of edges that are not in the Hamiltonian path,
later called chords.

1) Total genus calculation by boundary walk of the graph.
2) Genus calculation by position in the Hamiltonian path of the graph:
    a) using total genus calculation (iteration over vertices),
    b) using cache (iteration over chords).

All algorithms are implemented in the class RibbonGraph.
The script looks for data to analyze in the directory INPUT_DIR.
It may also be run for only specific graphs by providing a list of graph ids.
Usage:
    python genus.py graph_list.txt
    or
    genus.py

See README.md for more details.
"""


import builtins
import glob
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import viztracer

if "profile" not in globals() and not hasattr(builtins, "profile"):
    profile = lambda func: func  # noqa: E731  # pylint: disable=C3001


INPUT_DIR = "local_data"
OUTPUT_DIR = "local_output"
EXT = ".csv"


@dataclass
class Config:
    cache_version = True
    naive_version = True
    genus_only_version = True
    genus_only_dict_version = False
    # naive_version = False
    # cache_version = False
    _base_dir = Path(__file__).resolve().parent
    input_dir = _base_dir / INPUT_DIR
    output_dir = _base_dir / OUTPUT_DIR
    ext = EXT


class RibbonGraph:
    def __init__(self, chords):
        """Represent an embedding of a traceable abstract graph.
        The embedding is chosen so that a cyclic order of edges incident to a vertex v_i,
        1 <= i <= n, along the Hamiltonian path of length n is always the same:
        incoming edge (v_(i-1), v_i),
        chords (v_i, v_j),(v_i, v_k), i != j, i != k,
        outgoing edge (v_(i+1), v_i).

        chords: array of shape (n, 2) of integers, where n is the number of chords and
        each row is a pair of vertices (start id and end id)"""

        self._genus_by_position = []  # genus by position along a Hamiltonian path
        self.max_vertex_id = np.amax(chords)

        # -----------------------SORT CHORDS--------------------------------------------
        # Sort each chord/ sort a pair of vertices, so start id <= end id
        chords.sort(axis=1)

        # Sort chords (pair of vertices) by second column, if equal then by first column.
        # The largest vertex ID will be at the end of array and any subarray chords[:-i]
        # This prevents ID conflicts during vertex expansion when increasing IDs.
        # All subsequent algorithms (vertex expansion, genus calculation) depend on it.
        idx = np.lexsort(chords.T)
        chords = chords[idx]

        # -----------------------REMOVE NEIGHBOR CHORDS----------------------------------

        row_mask = np.append(True, np.diff(chords, axis=0).any(axis=1))
        chords = chords[row_mask]
        row_mask = chords[:, 1] - chords[:, 0] > 1
        self.chords = chords[row_mask]

        # -----------------------CONVERT TO R-FORM---------------------------------------
        self.r_form_chords = np.copy(self.chords)
        # Simplify graph if we have enough chords
        if self.chords.shape[0] >= 2:
            self._convert_to_r_form()

    @property
    def genus_by_position(self):
        if not self._genus_by_position:
            if self.chords.shape[0] < 2:
                self._genus_by_position = [0] * self.max_vertex_id
            else:
                self.calculate_genus_by_position()
        return self._genus_by_position

    #####################################################################################
    # region VERTEX EXPANSION ALGORITHM
    #####################################################################################

    @profile
    def _split_vertices(self, first_run=True):
        """Split vertices of degree > 3 (>2 for v_0 and v_n).
        Change self.r_form_chords (chords) in place.
        NOTE: self.r_form_chords need to be sorted (see init).

        FIRST RUN (axis=0)
        Split each vertex that is a start vertex for > 1 chord.
        After first run column 0 has no duplicates.

        SECOND RUN (axis=1)
        Split each vertex that is an end vertex for > 1 chord or -
        SPECIAL CASE: appears in both columns after the first run.
        """

        chords = self.r_form_chords

        # --------------- FIND VERTICES TO SPLIT ---------------------------------------
        if first_run:  # check only in column 0 (start vertices)
            frequency = np.unique(chords[:, 0], return_counts=True)
            axis = 0
        else:  # check both columns
            frequency = np.unique(chords, return_counts=True)
            axis = 1

        frequency = np.column_stack((frequency[0], frequency[1]))
        vertices_to_split = frequency[frequency[:, 1] > 1]

        # ---------------------------- SPLIT VERTICES ----------------------------------
        # Start from highest vertex id to avoid introducing id that already exist
        for v_id, v_count in vertices_to_split[::-1]:

            # --------------- SHIFT IDS -------------------------------------------------
            # Make room by shifting all ids > v_id upward
            # This creates space for splitting vertex v_id into v_count unique vertices
            # Example: if vertex 100 appears 4 times, shift all vertices >100 by +3
            np.putmask(chords, chords > v_id, chords + v_count - 1)

            # --------------- SPECIAL CASE ----------------------------------------------
            # A vertex ID might appear in both columns after the first run (e.g., as a
            # unique start-vertex and one or more times as an end-vertex). The first
            # pass ensures that any given v_id can appear at most ONCE in column 0
            # at this stage. This special case handles that single column 0
            # occurrence before proceeding with the normal expansion for duplicates
            # in column 1.
            if not first_run:
                first_column_positions = np.where(chords[:, 0] == v_id)[0]
                if first_column_positions.any():
                    # Split v_id in column 0 by shifting it up to v_(v_id+v_count-1)
                    chords[first_column_positions[0]][0] += v_count - 1
                # Continue with normal processing for column 1 duplicates

            # --------------- SPLIT VERTICES -------------------------------------------
            # Find v_id occurrences in current axis (column 0 or 1). Example:
            # for first run, if v_id=10 and v_count=3, then new ids would be: 12, 11, 10
            positions = np.where(chords[:, axis] == v_id)[0]
            if not positions.any():
                continue
            chords[positions, axis] += np.arange(positions.shape[0] - 1, -1, -1)

        # --------------- CONTINUE WITH SECOND PHASE ------------------------------------
        if first_run:
            self._split_vertices(first_run=False)

    # endregion ##########################################################################

    @profile
    def _convert_to_r_form(self):
        self._split_vertices()
        self.r_form_chords = self.relabel_vertices_consecutive(self.r_form_chords)
        ind = np.lexsort((self.r_form_chords[:, 0], self.r_form_chords[:, 1]))
        self.r_form_chords = self.r_form_chords[ind]
        # -----------------------------Sort original chords to match r_form_chords order
        # keeping original vertex IDs aligned with their transformed versions
        self.chords = self.chords[ind]

    def relabel_vertices_consecutive(self, chords):
        ind = np.argsort(np.argsort(chords.flatten()))
        relabeled_chords = np.array(range(chords.size))[ind]
        relabeled_chords.shape = (-1, 2)
        return relabeled_chords

    #####################################################################################
    # region CALCULATE GENUS BY BOUNDARY RIBBON GRAPH WALK  (TOTAL AND BY POSITION)
    #####################################################################################

    @profile
    def get_genus(self, chords):
        graph_walk = np.ones((chords.shape[0], 2, 2), dtype=int)
        boundary_components = 0
        max_vertex_id = np.amax(chords)

        # --- BUILD VERTEX LOOKUP DICTIONARY ---
        vertex_map = {}
        for i, (start, end) in enumerate(chords):
            vertex_map[start] = (i, 0)  # row (chord), col (axis)
            vertex_map[end] = (i, 1)

        while graph_walk.any():  # check if there are any unvisited vertex "sides"
            boundary_components += 1
            start_chord, start_axis, side = np.unravel_index(  # pylint: disable=W0632
                np.argmax(graph_walk == 1), graph_walk.shape
            )
            chord, axis = start_chord, start_axis
            while True:
                graph_walk[chord][axis][side] = 0  # mark start point as visited
                graph_walk[chord][1 - axis][1 - side] = 0  # jump along chord
                vertex_id = chords[chord][1 - axis]  # check vertex id we jump to

                # --- STEP TO NEIGHBOR VERTEX ALONG HAMILTONIAN PATH --------------------
                # for side = 0 we move to v_(id - 1), for side = 1 we move to v_(id + 1)
                vertex_id += 2 * side - 1
                vertex_id %= max_vertex_id + 1  # cyclically wrap around path ends

                # --- USE DICTIONARY FOR O(1) LOOKUP ---
                chord, axis = vertex_map[vertex_id]

                if chord == start_chord and axis == start_axis:
                    break  # we have completed a full walk around the boundary

        genus = int((1 + chords.shape[0] - boundary_components) / 2)  # Euler formula
        return genus

    @profile
    def calculate_genus_by_position(self):
        """Calculate genus by position in Hamiltonian path by iterating over vertices."""
        length = 1
        genus = 0
        for i in range(self.max_vertex_id):  # iterate over all vertices
            row_mask = self.chords[:, 1] <= i + 1  # all chords ending before vertex i+1
            chords = self.r_form_chords[row_mask]
            if chords.shape[0] > length:  # if new chord set is longer than previous one
                chords = self.relabel_vertices_consecutive(chords)
                genus = self.get_genus(chords)  # calculate genus for new chord set
                length = chords.shape[0]
            self._genus_by_position.append(genus)


# endregion ############################################################################


#########################################################################################
# region CACHED RIBBON GRAPH - INHERITS FROM RIBBONGRAPH AND OVERRIDES METHODS
#########################################################################################


class CachedRibbonGraph(RibbonGraph):
    def __init__(self, chords):
        """Cached version of RibbonGraph that uses caching for genus calculation."""
        super().__init__(chords)
        self.jumps = {}

    @profile
    def calculate_genus_by_position(self):
        """Calculate genus by position in Hamiltonian path by iterating over chords."""
        genus = 0  # current genus value
        last_vertex = 0  # needed for original vertices with many chords
        for row_id in range(self.r_form_chords.shape[0]):
            new_vertex = self.chords[row_id][1]  # original end vertex id of new chord
            for _ in range(new_vertex - last_vertex):
                # genus does not change if no new chord is added
                self._genus_by_position.append(genus)
            # genus may change if new chord is added
            genus += self.is_chord_1_boundary(row_id)

            self._genus_by_position[new_vertex - 1] = genus
            last_vertex = new_vertex
        for _ in range(self.max_vertex_id - last_vertex):
            # fill values for rest original vertices with no chords
            self._genus_by_position.append(genus)

    # ======== GENUS CHANGE FOR A NEW CHORD =============================================
    @profile
    def is_chord_1_boundary(self, row_id):
        """Each step in the following loop consists of two phases:
        1) 'footsteps' along vertices without 'extra-chords'
        2) a 'jump' along a chord if one is found in the dictionary self.jumps
        The method is called for each new chord and self.jumps is updated.
        """
        last_end = self.r_form_chords[row_id][1]  # r-form end vertex id
        last_start = self.r_form_chords[row_id][0]  # r-form start vertex id

        # ----- UPDATE THE jumps DICTIONARY WITH THE NEW CHORD ----------
        self.jumps[last_end] = last_start
        self.jumps[last_start] = last_end

        current = last_start + 1  # 'footstep' from the vertex last_start
        path_begin = last_end  # used for memoization
        shortcut_to_save = True  # used for memoization - there is no extra chord
        while current != last_start:  # walk until we return to the start vertex

            # "FOOTSTEP" UNTIL WE FIND A VERTEX WITH CHORD
            if current not in self.jumps:  # a vertex (currently) without chord
                # --- MEMOIZATION --------------------------------------------------------
                # shortcut_to_save means we jumped at least once
                # next time we will use the shortcut
                # note that we can only apply this memoization if we jump exclusively
                # vertices without chords may get chord in next iteration
                if shortcut_to_save:
                    self.jumps[path_begin] = current - 1
                    shortcut_to_save = False
                current += 1
                continue

            # VERTEX WITH A CHORD WAS FOUND
            if current == last_end:  # new chord has two boundaries
                return False
            if not shortcut_to_save:  # used for memoization
                # we will "jump", so we can update self.jumps
                path_begin = current
                shortcut_to_save = True
            current = self.jumps[current] + 1

        # THE NEW CHORD HAS ONLY ONE BOUNDARY - GENUS INCREASES BY ONE
        # the walk reached the same chord again but we would jump in opposite direction
        # i.e. we reached the same vertex again but we didn't finish the boundary walk
        return True


# endregion ############################################################################


@profile
def cache_boundary_algorithm(chords):
    with viztracer.VizTracer(output_file="cache_boundary_algorithm.json", verbose=0):
        graph = CachedRibbonGraph(chords)
        graph.calculate_genus_by_position()
    return graph.genus_by_position


@profile
def boundary_algorithm(chords):
    with viztracer.VizTracer(output_file="boundary_algorithm.json", verbose=0):
        graph = RibbonGraph(chords)
        graph.calculate_genus_by_position()
    return graph.genus_by_position


@profile
def genus_only_algorithm(chords):
    with viztracer.VizTracer(output_file="genus_only_trace.json", verbose=0):
        graph = RibbonGraph(chords)
        if graph.chords.shape[0] >= 2:
            final_genus = graph.get_genus(graph.r_form_chords)
        else:
            final_genus = 0
    return final_genus


def main(config, graph_ids):
    os.makedirs(config.output_dir, exist_ok=True)

    for graph_id in graph_ids:
        file_path = graph_id + config.ext
        # output_path = Path(config.output_dir, file_path)
        input_path = Path(config.input_dir, file_path)

        print("\nGraph: " + graph_id)

        try:
            chords = pd.read_csv(
                input_path, skip_blank_lines=True, header=None, dtype=int
            )
            chords = np.array(chords)
        except pd.errors.EmptyDataError:
            # Empty file = valid graph with no chords (genus = 0)
            print("empty file, genus: 0")
            continue
        if config.genus_only_version:
            final_genus = genus_only_algorithm(chords)
            print("genus (numpy version):", final_genus)

        if config.genus_only_dict_version:
            final_genus_dict = genus_only_algorithm(chords)
            print("genus (dict version): ", final_genus_dict)

        genus_map = None
        naive_genus_map = None

        if config.cache_version:
            genus_map = cache_boundary_algorithm(chords)
            # np.savetxt(output_path, genus_map, fmt="%i")
        if config.naive_version:
            naive_genus_map = boundary_algorithm(chords)
            # np.savetxt(output_path, naive_genus_map, fmt="%i")
        if not config.cache_version or not config.naive_version:
            continue
        if genus_map is not None and naive_genus_map is not None:
            assert naive_genus_map == genus_map, f"Disagree for {graph_id}"
        if len(genus_map) > 0:
            print("total genus: ", genus_map[-1])
        else:
            print("Empty genus result")


if __name__ == "__main__":
    conf = Config()
    if len(sys.argv) > 1:
        graph_list = sys.argv[1]
        with open(graph_list, "r", encoding="utf-8") as f:
            ids = f.read().splitlines()
    else:
        input_paths = glob.glob("*" + conf.ext, root_dir=conf.input_dir)
        ids = [Path(input_path).stem for input_path in input_paths]
    main(conf, graph_ids=ids)
