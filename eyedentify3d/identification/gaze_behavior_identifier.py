import pandas as pd
from typing import Self
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


from ..utils.data_utils import DataObject
from ..data_parsers.abstract_data import EmptyData
from ..utils.sequence_utils import get_sequences_in_range
from ..utils.check_utils import check_save_name
from ..utils.plot_utils import format_color_to_rgb
from ..time_range import TimeRange
from ..data_parsers.reduced_data import ReducedData
from ..error_type import ErrorType
from ..identification.behavior_type import BehaviorType
from ..identification.invalid import InvalidEvent
from ..identification.blink import BlinkEvent
from ..identification.saccade import SaccadeEvent
from ..identification.visual_scanning import VisualScanningEvent
from ..identification.inter_saccades import InterSaccadicEvent
from ..identification.fixation import FixationEvent
from ..identification.smooth_pursuit import SmoothPursuitEvent


class GazeBehaviorIdentifier:
    """
    The main object to identify gaze behavior.
    Please note that the `data_object` will be modified each time an event is detected, so that only the frames
    available for detection are left in the object.
    """

    def __init__(
        self,
        data_object: DataObject,
    ):
        """
        Parameters
        ----------
        data_object: The EyeDentify3d object containing the parsed eye-tracking data.
        """
        # Initial attributes
        self.data_object = data_object

        # Extended attributes
        self.blink: BlinkEvent = BehaviorType()
        self.invalid: InvalidEvent = BehaviorType()
        self.saccade: SaccadeEvent = BehaviorType()
        self.visual_scanning: VisualScanningEvent = BehaviorType()
        self.inter_saccadic_sequences: InterSaccadicEvent = BehaviorType()
        self.fixation: FixationEvent = BehaviorType()
        self.smooth_pursuit: SmoothPursuitEvent = BehaviorType()
        self.unavailable_indices: np.ndarray[int] = None
        self.fast_frame_indices: np.ndarray[bool] = None
        self._initialize_unavailable_indices()
        self.is_finalized = False

    @property
    def data_object(self):
        return self._data_object

    @data_object.setter
    def data_object(self, value: DataObject):
        if not isinstance(value, DataObject):
            raise ValueError(
                f"The data_object must be an instance of HtcViveProData, PupilInvisibleData, PicoNeoData, or EmptyData, got {value}."
            )
        self._data_object = value

    def _initialize_unavailable_indices(self):
        if isinstance(self.data_object, EmptyData):
            self.unavailable_indices = np.empty(0, dtype=bool)
        else:
            self.unavailable_indices = np.empty((self.data_object.time_vector.shape[0],), dtype=bool)
        self.unavailable_indices.fill(False)

    def remove_bad_frames(self, event_identifier):
        """
        Removing the frames where the eyes are closed (blink is detected) or when the data is invalid, as it does not
        make sense to have a gaze orientation when the eyes are closed.
        """
        if not hasattr(event_identifier, "frame_indices"):
            raise RuntimeError(
                "The event identifier must have a 'frame_indices' attribute. This should not happen, please contact the developer."
            )

        self.data_object.eye_direction[:, event_identifier.frame_indices] = np.nan
        self.data_object.gaze_direction[:, event_identifier.frame_indices] = np.nan

    def set_unavailable_frames(self, event_identifier):
        """
        When an event is identified at a frame, this frame becomes identified and is not available for further
        identification, as events are mutually exclusive and have a detection priority ordering.
        This method should be called each time an event is identified, so that the data object is updated accordingly.
        """
        if not hasattr(event_identifier, "frame_indices"):
            raise RuntimeError(
                "The event identifier must have a 'frame_indices' attribute. This should not happen, please contact the developer."
            )

        self.unavailable_indices[event_identifier.frame_indices] = True

    def detect_blink_sequences(self, eye_openness_threshold: float = 0.5):
        """
        Detects blink sequences in the data object.

        Parameters
        ----------
        eye_openness_threshold: The threshold for the eye openness to consider a blink event. Default is 0.5.
        """
        if not isinstance(self.data_object, EmptyData):
            self.blink = BlinkEvent(self.data_object, eye_openness_threshold)
            self.blink.initialize()
            self.remove_bad_frames(self.blink)
            self.set_unavailable_frames(self.blink)

    def detect_invalid_sequences(self):
        """
        Detects invalid sequences in the data object.
        """
        if not isinstance(self.data_object, EmptyData):
            self.invalid = InvalidEvent(self.data_object)
            self.invalid.initialize()
            self.remove_bad_frames(self.invalid)
            self.set_unavailable_frames(self.invalid)

    def detect_saccade_sequences(
        self,
        min_acceleration_threshold: float = 4000,
        nb_acceleration_frames: int = 2,
        velocity_window_size: float = 0.52,
        velocity_factor: float = 5.0,
    ):
        """
        Detects saccade sequences in the data object.

        Parameters
        ----------
        min_acceleration_threshold: The minimal threshold for the eye angular acceleration to consider a saccade in deg/s².
        nb_acceleration_frames: The number of consecutive frames where the eye angular acceleration must be above the
            min_acceleration_threshold to consider a saccade.
        velocity_window_size: The length in seconds of the window used to compute the rolling median of the eye angular
            velocity. This rolling median is used to identify when the eye angular velocity is larger than usual.
        velocity_factor: The factor by which the eye angular velocity must be larger than the rolling median to consider
            a saccade. Default is 5, meaning that the eye angular velocity must be larger than 5 times the rolling
            median to be considered a saccade.
        """
        if not isinstance(self.data_object, EmptyData):
            self.saccade = SaccadeEvent(
                self.data_object,
                self.unavailable_indices,
                min_acceleration_threshold,
                nb_acceleration_frames,
                velocity_window_size,
                velocity_factor,
            )
            self.saccade.initialize()
            self.set_unavailable_frames(self.saccade)

    def detect_visual_scanning_sequences(self, min_velocity_threshold: float = 100, minimal_duration: float = 0.040):
        """
        Detects visual scanning sequences in the data object.

        Parameters
        ----------
        min_velocity_threshold: The minimal threshold for the gaze angular velocity to consider a visual scanning
            event, in deg/s. Default is 100 deg/s.
        minimal_duration: The minimal duration of the visual scanning event, in seconds. Default is 0.1 seconds.
        """
        if not isinstance(self.data_object, EmptyData):
            self.visual_scanning = VisualScanningEvent(
                self.data_object,
                self.unavailable_indices,
                min_velocity_threshold,
                minimal_duration,
            )
            self.visual_scanning.initialize()

            # Remove frames where visual scanning events are detected
            self.set_unavailable_frames(self.visual_scanning)
            # Also remove all frames where the velocity is above threshold, as these frames are not available for the
            # detection of other events. Please note that these frames might not be part of a visual scanning event if the
            # velocity is not maintained for at least minimal_duration.
            self.fast_frame_indices = np.where(
                np.abs(self.data_object.gaze_angular_velocity) > self.visual_scanning.min_velocity_threshold
            )[0]
            self.unavailable_indices[self.fast_frame_indices] = True

    def detect_fixation_and_smooth_pursuit_sequences(
        self,
        inter_saccade_minimal_duration: float = 0.04,
        fixation_minimal_duration: float = 0.04,
        smooth_pursuit_minimal_duration: float = 0.04,
        window_duration: float = 0.022,
        window_overlap: float = 0.006,
        eta_p: float = 0.001,
        eta_d: float = 0.45,
        eta_cd: float = 0.5,
        eta_pd: float = 0.2,
        eta_max_fixation: float = 1.9,
        eta_min_smooth_pursuit: float = 1.7,
        phi: float = 45,
        main_movement_axis: int = 0,
    ):
        """
        Detects fixation and smooth pursuit sequences in the data object.

        Parameters
        ----------
        inter_saccade_minimal_duration: The minimal duration of the intersaccadic events, in seconds.
        fixation_minimal_duration: The minimal duration of the fixation events, in seconds.
        smooth_pursuit_minimal_duration: The minimal duration of the smooth pursuit events, in seconds.
        window_duration: The duration of the window (in seconds) used to compute the coherence of the inter-saccadic
            sequences.
        window_overlap: The overlap between two consecutive windows (in seconds)
        eta_p: The threshold for the p-value of the Rayleigh test to classify the inter-saccadic sequences as coherent
            or incoherent.
        eta_d: The threshold for the gaze direction dispersion (without units).
        eta_cd: The threshold for the consistency of direction (without units).
        eta_pd: The threshold for the position displacement (without units).
        phi: The threshold for the similar angular range (in degrees).
        eta_max_fixation: The threshold for the maximum fixation range (in degrees).
        eta_min_smooth_pursuit: The threshold for the minimum smooth pursuit range (in degrees).
        main_movement_axis: The index of the axis on which the most gaze movement happen (this is only used to reduce
        numerical artifacts, it should have a large impact on the results).

        Note that the default values for the parameters
            `minimal_duration` = 40 ms
            `window_duration` = 22 ms
            `window_overlap` = 6 ms
            `eta_p` = 0.01 -> in 3D we rather recommend to use 0.001
            `eta_d` = 0.45
            `eta_cd` = 0.5
            `eta_pd` = 0.2
            `eta_max_fixation` = 1.9 deg
            `eta_min_smooth_pursuit` = 1.7 deg
            `phi` = 45 deg
            are taken from Larsson et al. (2015), but they should be modified to fit your experimental setup
            (acquisition frequency and task).
        """
        if not isinstance(self.data_object, EmptyData):
            self.inter_saccadic_sequences = InterSaccadicEvent(
                self.data_object,
                self.unavailable_indices,
                inter_saccade_minimal_duration,
                window_duration,
                window_overlap,
                eta_p,
                eta_d,
                eta_cd,
                eta_pd,
                eta_max_fixation,
                eta_min_smooth_pursuit,
                phi,
                main_movement_axis,
            )
            self.inter_saccadic_sequences.initialize()

            self.fixation = FixationEvent(
                self.data_object,
                self.unavailable_indices,
                self.inter_saccadic_sequences.fixation_indices,
                fixation_minimal_duration,
            )
            self.fixation.initialize()

            self.smooth_pursuit = SmoothPursuitEvent(
                self.data_object,
                self.unavailable_indices,
                self.inter_saccadic_sequences.smooth_pursuit_indices,
                smooth_pursuit_minimal_duration,
            )
            self.smooth_pursuit.initialize()
            self.inter_saccadic_sequences.finalize(self.fixation.sequences, self.smooth_pursuit.sequences)

            self.set_unavailable_frames(self.fixation)
            self.set_unavailable_frames(self.smooth_pursuit)

    def _get_all_sequences(self):
        sequences = []
        if isinstance(self.blink, BlinkEvent):
            sequences += self.blink.sequences
        if isinstance(self.saccade, SaccadeEvent):
            sequences += self.saccade.sequences
        if isinstance(self.visual_scanning, VisualScanningEvent):
            sequences += self.visual_scanning.sequences
        if isinstance(self.fixation, FixationEvent):
            sequences += self.fixation.sequences
        if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
            sequences += self.smooth_pursuit.sequences
        return sequences

    @property
    def unidentified_indices(self):
        """
        Returns the indices of the frames that are not identified as any event.
        Here we deliberately exclude frames that have a large gaze velocity but that are not part of a visual scanning
        """
        if isinstance(self.data_object, EmptyData):
            return np.empty(0, dtype=bool)
        else:
            unidentified_indices = np.ones(
                (self.data_object.time_vector.shape[0]), dtype=bool
            )  # Initialize as all frames identified

            for sequence in self._get_all_sequences():
                if len(sequence) != 0:
                    unidentified_indices[sequence] = False  # Mark identified frames as False

            return unidentified_indices

    @property
    def identified_indices(self):
        """
        Update the identified frames based on the identified sequences.
        This is useful to avoid fast and invalid frames that were previously accounted.
        """
        if isinstance(self.data_object, EmptyData):
            return np.empty(0, dtype=bool)
        else:
            identified_indices = np.empty((self.data_object.time_vector.shape[0],), dtype=bool)
            identified_indices.fill(False)
            for sequence in self._get_all_sequences():
                if len(sequence) != 0:
                    identified_indices[sequence] = True  # Mark identified frames as True

            return identified_indices

    def identified_ratio(self):
        """
        Get the proportion of the trail when it was possible to identify a gaze behavior.
        """
        identified_ratio = 0
        if isinstance(self.blink, BlinkEvent):
            identified_ratio += self.blink.ratio()
        if isinstance(self.saccade, SaccadeEvent):
            identified_ratio += self.saccade.ratio()
        if isinstance(self.visual_scanning, VisualScanningEvent):
            identified_ratio += self.visual_scanning.ratio()
        if isinstance(self.fixation, FixationEvent):
            identified_ratio += self.fixation.ratio()
        if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
            identified_ratio += self.smooth_pursuit.ratio()
        return identified_ratio

    def unidentified_ratio(self):
        """
        Get the proportion of the trial when it was not possible to identify a gaze behavior.
        """
        return 1 - self.identified_ratio()

    @property
    def all_good_sequences(self):
        """
        Get all sequences identified in the data object.
        """
        sequences = []
        if isinstance(self.blink, BlinkEvent):
            sequences += self.blink.sequences
        if isinstance(self.saccade, SaccadeEvent):
            sequences += self.saccade.sequences
        if isinstance(self.visual_scanning, VisualScanningEvent):
            sequences += self.visual_scanning.sequences
        if isinstance(self.fixation, FixationEvent):
            sequences += self.fixation.sequences
        if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
            sequences += self.smooth_pursuit.sequences
        return sequences

    def validate_sequences(self):
        """
        Check if there were problems in the classification algorithm by making sure that there is no overlapping between
        sequences as each frame can only be part of one sequence (except invalid and blink).
        """
        # Blinks and invalid data must not overlap with any other sequences
        if isinstance(self.blink, BlinkEvent):
            for blink in self.blink.sequences + self.invalid.sequences:
                sequences = []
                if isinstance(self.saccade, SaccadeEvent):
                    sequences += self.saccade.sequences
                if isinstance(self.visual_scanning, VisualScanningEvent):
                    sequences += self.visual_scanning.sequences
                if isinstance(self.inter_saccadic_sequences, InterSaccadicEvent):
                    sequences += self.inter_saccadic_sequences.sequences
                if isinstance(self.fixation, FixationEvent):
                    sequences += self.fixation.sequences
                if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
                    sequences += self.smooth_pursuit.sequences
                for sequence in sequences:
                    if any(item in blink for item in sequence):
                        raise RuntimeError(
                            "Problem: Blink or Invalid data sequence overlap with another sequence."
                            "This should not happen, please contact the developer."
                        )

        # Saccades, visual scanning, fixations, and smooth pursuits must not overlap with each other
        if isinstance(self.saccade, SaccadeEvent):
            for saccade in self.saccade.sequences:
                sequences = []
                if isinstance(self.visual_scanning, VisualScanningEvent):
                    sequences += self.visual_scanning.sequences
                if isinstance(self.inter_saccadic_sequences, InterSaccadicEvent):
                    sequences += self.inter_saccadic_sequences.sequences
                if isinstance(self.fixation, FixationEvent):
                    sequences += self.fixation.sequences
                if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
                    sequences += self.smooth_pursuit.sequences
                for sequence in sequences:
                    if any(item in saccade for item in sequence):
                        raise RuntimeError(
                            "Problem: Saccade sequence overlap with Inter-saccadic, Visual scanning, Fixation, or Smooth pursuit sequences"
                            "This should not happen, please contact the developer."
                        )

        if isinstance(self.visual_scanning, VisualScanningEvent):
            for visual_scanning in self.visual_scanning.sequences:
                sequences = []
                if isinstance(self.inter_saccadic_sequences, InterSaccadicEvent):
                    sequences += self.inter_saccadic_sequences.sequences
                if isinstance(self.fixation, FixationEvent):
                    sequences += self.fixation.sequences
                if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
                    sequences += self.smooth_pursuit.sequences
                for sequence in sequences:
                    if any(item in visual_scanning for item in sequence):
                        raise RuntimeError(
                            "Problem:  Visual scanning sequence overlap with Inter-saccadic, Fixation, or Smooth pursuit sequences"
                            "This should not happen, please contact the developer."
                        )

        if isinstance(self.fixation, FixationEvent):
            for fixation in self.fixation.sequences:
                if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
                    for sequence in self.smooth_pursuit.sequences:
                        if any(item in fixation for item in sequence):
                            raise RuntimeError(
                                "Problem: Fixation sequence overlap with Smooth pursuit sequences"
                                "This should not happen, please contact the developer."
                            )

        # Check that inter-saccadic sequences are all fixations, smooth pursuits, or unknown sequences
        if isinstance(self.fixation, FixationEvent) and isinstance(self.smooth_pursuit, SmoothPursuitEvent):
            if (len(self.fixation.sequences) + len(self.smooth_pursuit.sequences)) > len(
                self.inter_saccadic_sequences.sequences
            ):
                raise RuntimeError(
                    "There is more inter-saccadic sequences than there are fixations + smooth pursuits."
                    "This should not happen, please contact the developer."
                )
            for sequence in self.fixation.sequences + self.smooth_pursuit.sequences:
                for frame in sequence:
                    if frame not in self.inter_saccadic_sequences.frame_indices:
                        raise RuntimeError(
                            "There is a fixation or smooth pursuit sequence that is not part of an inter-saccadic sequence."
                            "This should not happen, please contact the developer."
                        )

        # Check that the identified frames are the frames in the sequences
        for sequence in self.all_good_sequences:
            if not np.all(self.identified_indices[sequence]):
                raise RuntimeError(
                    "There are frames that are not considered as identified, but that are part of an event sequence."
                    "This should not happen, please contact the developer."
                )
        for frame in np.where(self.unidentified_indices)[0]:
            if frame in np.where(self.identified_indices)[0]:
                raise RuntimeError(
                    "There are frames that are considered as unidentified, but that are also considered as identified."
                    "This should not happen, please contact the developer."
                )
            for sequence in self.all_good_sequences:
                if frame in sequence:
                    raise RuntimeError(
                        "There are frames that are considered as unidentified, but that are part of an event sequence."
                        "This should not happen, please contact the developer."
                    )

    def compute_metrics(self):
        """
        The metrics are computed at the end for each event type to allow skipping the initialization of the Events.
        """
        if isinstance(self.saccade, SaccadeEvent):
            self.saccade.measure_saccade_amplitude()

        if isinstance(self.inter_saccadic_sequences, InterSaccadicEvent):
            if isinstance(self.fixation, FixationEvent):
                self.fixation.measure_search_rate()
            if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
                self.smooth_pursuit.measure_smooth_pursuit_trajectory()

    def finalize(self):
        self.validate_sequences()
        self.compute_metrics()
        self.is_finalized = True

    def _get_event_at_split_timing(
        self, timing: float, time_vector: np.ndarray[float], dt: float, error_type: ErrorType
    ) -> tuple[str, int, int]:

        for sequence_type, sequence_list in (
            ("Blink", self.blink.sequences if isinstance(self.blink, BlinkEvent) else []),
            ("Invalid", self.invalid.sequences if isinstance(self.invalid, InvalidEvent) else []),
            ("Saccade", self.saccade.sequences if isinstance(self.saccade, SaccadeEvent) else []),
            (
                "Visual scanning",
                self.visual_scanning.sequences if isinstance(self.visual_scanning, VisualScanningEvent) else [],
            ),
            ("Fixation", self.fixation.sequences if isinstance(self.fixation, FixationEvent) else []),
            (
                "Smooth pursuit",
                self.smooth_pursuit.sequences if isinstance(self.smooth_pursuit, SmoothPursuitEvent) else [],
            ),
        ):
            for sequence in sequence_list:
                beginning_time = time_vector[sequence[0]]
                end_time = time_vector[sequence[-1]]
                if beginning_time <= timing <= end_time:
                    # We found the event at the split timing
                    event_at_split = sequence_type

                    # Remove this event but write it in a file so that we know what was removed
                    error_str = f"{sequence_type} : {np.round(end_time - beginning_time, decimals=5)} s ----"
                    error_type(error_str)

                    return event_at_split, time_vector[sequence[0]], time_vector[sequence[-1]]

        # There was no event happening at the split timing
        return None, timing, timing

    def _get_a_reduced_gaze_behavior_identifier(self, time_range: TimeRange) -> Self | None:

        if isinstance(self.data_object, EmptyData):
            return EmptyData()
        else:
            nb_frames = len(
                np.where(
                    np.logical_and(
                        self.data_object.time_vector >= time_range.min_time,
                        self.data_object.time_vector <= time_range.max_time,
                    )
                )[0]
            )
            if nb_frames < 3:
                reduced_data_object = EmptyData()
            else:
                # Build a reduced data object based on the time range
                reduced_data_object = ReducedData(
                    self.data_object.dt,
                    self.data_object.time_vector,
                    self.data_object.right_eye_openness,
                    self.data_object.left_eye_openness,
                    self.data_object.eye_direction,
                    self.data_object.head_angles,
                    self.data_object.gaze_direction,
                    self.data_object.head_angular_velocity,
                    self.data_object.head_velocity_norm,
                    self.data_object.data_invalidity,
                    time_range,
                )

            # Build a reduced GazeBehaviorIdentifier
            reduced_gaze_behavior_identifier = GazeBehaviorIdentifier(reduced_data_object)

            # Blink
            reduced_gaze_behavior_identifier.blink = BlinkEvent(reduced_data_object).from_sequences(
                get_sequences_in_range(self.data_object.time_vector, time_range, self.blink.sequences)
            )

            # Invalid
            reduced_gaze_behavior_identifier.invalid = InvalidEvent(reduced_data_object).from_sequences(
                get_sequences_in_range(self.data_object.time_vector, time_range, self.invalid.sequences)
            )

            # Saccade
            reduced_gaze_behavior_identifier.saccade = SaccadeEvent(reduced_data_object).from_sequences(
                get_sequences_in_range(self.data_object.time_vector, time_range, self.saccade.sequences)
            )

            # Visual Scanning
            reduced_gaze_behavior_identifier.visual_scanning = VisualScanningEvent(reduced_data_object).from_sequences(
                get_sequences_in_range(self.data_object.time_vector, time_range, self.visual_scanning.sequences)
            )

            # Inter-saccadic
            reduced_gaze_behavior_identifier.inter_saccadic_sequences = InterSaccadicEvent(
                reduced_data_object
            ).from_sequences(
                get_sequences_in_range(
                    self.data_object.time_vector, time_range, self.inter_saccadic_sequences.sequences
                )
            )

            # Fixation
            reduced_gaze_behavior_identifier.fixation = FixationEvent(reduced_data_object).from_sequences(
                get_sequences_in_range(self.data_object.time_vector, time_range, self.fixation.sequences)
            )

            # Smooth Pursuit
            reduced_gaze_behavior_identifier.smooth_pursuit = SmoothPursuitEvent(reduced_data_object).from_sequences(
                get_sequences_in_range(self.data_object.time_vector, time_range, self.smooth_pursuit.sequences)
            )

            # Fast frame indices
            first_index_in_old_time_vector = time_range.get_indices(self.data_object.time_vector)
            if first_index_in_old_time_vector.shape[0] == 0:
                reduced_gaze_behavior_identifier.fast_frame_indices = np.array([], dtype=int)
            else:
                fast_frame_indices = []
                for i in self.fast_frame_indices:
                    if i in time_range.get_indices(self.data_object.time_vector):
                        fast_frame_indices += [int(i)]
                reduced_gaze_behavior_identifier.fast_frame_indices = (
                    np.array(fast_frame_indices) - first_index_in_old_time_vector[0]
                )

            # Finalize
            reduced_gaze_behavior_identifier.finalize()

            return reduced_gaze_behavior_identifier

    def split(
        self, split_timings: list[float], event_at_split_handling: ErrorType = ErrorType.PRINT
    ) -> list["GazeBehaviorIdentifier"]:
        """
        Split the GazeBehaviorIdentifier into multiple instances based on the provided split timings.
        Note: the event sequence happening at the splitting will be excluded from both sides of the split.
        Please open an issue on GitHub if you want tohave the possibility to split the event to have one part of the
        event on each side of the split.

        Parameters
        ----------
        split_timings: A list of timestamps (in seconds) where the data should be split.
        event_at_split_handling: How to handle the event that is happening at the split timing. Default is
        ErrorType.PRINT, which prints the type of event and its duration.

        Returns
        -------
        A list of GazeBehaviorIdentifier instances, each containing data from a specific time segment.
        """

        if not self.is_finalized:
            raise RuntimeError(
                "The GazeBehaviorIdentifier must be finalized before splitting. Please call finalize() first."
            )

        if isinstance(self.data_object, EmptyData):
            gaze_behavior_identifiers = [GazeBehaviorIdentifier(EmptyData()) for _ in range(len(split_timings) + 1)]
        else:
            gaze_behavior_identifiers = []
            beginning_time = self.data_object.time_vector[0]
            for timing in split_timings:
                event_at_split, end_time, new_beginning_time = self._get_event_at_split_timing(
                    timing, self.data_object.time_vector, self.data_object.dt, event_at_split_handling
                )
                time_range = TimeRange(beginning_time, end_time + 1e-6)
                reduced_gaze_behavior_identifier = self._get_a_reduced_gaze_behavior_identifier(time_range)
                gaze_behavior_identifiers += [reduced_gaze_behavior_identifier]

                beginning_time = new_beginning_time

            time_range = TimeRange(beginning_time, self.data_object.time_vector[-1])
            reduced_gaze_behavior_identifier = self._get_a_reduced_gaze_behavior_identifier(time_range)
            gaze_behavior_identifiers += [reduced_gaze_behavior_identifier]

        return gaze_behavior_identifiers

    def plot(self, save_name: str = None, live_show: bool = True) -> plt.Figure:
        """
        Plot all the detected gaze behaviors.

        Parameters
        ----------
        save_name: The name under which to save the figure. If None is provided, the figure is not saved.
        live_show: If the figure should be shown immediately. Please note that showing the figure is blocking.
        """

        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        ax.set_title("Detected gaze behaviors")

        # Plot the gaze vector and the identified sequences
        if isinstance(self.data_object, EmptyData):
            raise RuntimeError(f"Plotting of EmptyData not possible.")

        self.data_object.plot_gaze_vector(ax=ax)
        if isinstance(self.invalid, InvalidEvent):
            self.invalid.add_sequence_to_plot(ax=ax)
        if isinstance(self.blink, BlinkEvent):
            self.blink.add_sequence_to_plot(ax=ax)
        if isinstance(self.saccade, SaccadeEvent):
            self.saccade.add_sequence_to_plot(ax=ax)
        if isinstance(self.visual_scanning, VisualScanningEvent):
            self.visual_scanning.add_sequence_to_plot(ax=ax)
        if isinstance(self.fixation, FixationEvent):
            self.fixation.add_sequence_to_plot(ax=ax)
        if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
            self.smooth_pursuit.add_sequence_to_plot(ax=ax)

        ax.set_xlim((self.data_object.time_vector[0], self.data_object.time_vector[-1]))
        ax.set_ylabel("Gaze orientation [without units]")
        ax.legend(bbox_to_anchor=(1.02, 0.7))
        ax.set_xlabel("Time [s]")

        plt.subplots_adjust(bottom=0.15, top=0.90, left=0.1, right=0.7, hspace=0.15)

        # If wanted, save the figure
        if save_name is not None:
            extension = check_save_name(save_name)
            plt.savefig(save_name, format=extension)

        if live_show:
            plt.show()

        return fig  # for plot tests

    def animate(self) -> None:
        """
        Animate the head (3 rotations) and eye (2 rotations) movements.
        """

        try:
            import pyorerun
        except ImportError:
            raise ImportError(
                "The pyorerun package is required to animate the gaze behaviors. Please install it using "
                "'conda install -c conda-forge pyorerun'."
            )

        if isinstance(self.data_object, EmptyData):
            raise RuntimeError(f"Animation of EmptyData not possible.")

        # Setting the gaze end point color based on the identified event in progress
        colors_timeseries = np.zeros((1, self.data_object.nb_frames, 3))
        # Initialize everything to black
        colors_timeseries[0, :, :] = format_color_to_rgb("black")
        if isinstance(self.blink, BlinkEvent):
            for sequence in self.blink.sequences:
                colors_timeseries[0, sequence, :] = format_color_to_rgb("tab:green")
        if isinstance(self.saccade, SaccadeEvent):
            for sequence in self.saccade.sequences:
                colors_timeseries[0, sequence, :] = format_color_to_rgb("tab:blue")
        if isinstance(self.visual_scanning, VisualScanningEvent):
            for sequence in self.visual_scanning.sequences:
                colors_timeseries[0, sequence, :] = format_color_to_rgb("tab:pink")
        if isinstance(self.fixation, FixationEvent):
            for sequence in self.fixation.sequences:
                colors_timeseries[0, sequence, :] = format_color_to_rgb("tab:purple")
        if isinstance(self.smooth_pursuit, SmoothPursuitEvent):
            for sequence in self.smooth_pursuit.sequences:
                colors_timeseries[0, sequence, :] = format_color_to_rgb("tab:orange")

        # loading biorbd model
        current_path = Path(__file__).parent.as_posix()
        biorbd_model = pyorerun.BiorbdModel(current_path + "/../model/head_model.bioMod")
        viz = pyorerun.PhaseRerun(self.data_object.time_vector)

        biorbd_model.options.markers_color = (255, 255, 255)

        # Add the gaze endpoint as a persistent marker of the color associated with the behavior
        biorbd_model.options.persistent_markers = pyorerun.PersistentMarkerOptions(
            marker_names=["gaze"],
            radius=0.005,
            color=colors_timeseries,
            nb_frames=200,
            show_labels=False,
        )

        # Add the gaze vector
        viz.add_xp_vector(
            name="gaze",
            num=0,
            vector_origin=np.zeros((3, self.data_object.nb_frames)),
            vector_endpoint=self.data_object.gaze_direction,
        )
        q = np.vstack(
            (
                self.data_object.head_angles * np.pi / 180,
                self.data_object.gaze_direction,
            )
        )
        viz.add_animated_model(biorbd_model, q)
        viz.rerun("animation")

    def get_results(self, **kwarg) -> pd.DataFrame:
        """
        Collects the results from all detected gaze behaviors into a single pandas data frame.

        Parameters
        ----------
        kwarg: Additional keyword arguments to be added to the results data frame (e.g., participant_id, trial_id).
        """
        if not self.is_finalized:
            raise RuntimeError(
                "The GazeBehaviorIdentifier must be finalized before getting the results. Please call finalize() first."
            )

        # Collect results from each event type
        blink_results = self.blink.get_results() if isinstance(self.blink, BlinkEvent) else {}
        invalid_results = self.invalid.get_results() if isinstance(self.invalid, InvalidEvent) else {}
        saccade_results = self.saccade.get_results() if isinstance(self.saccade, SaccadeEvent) else {}
        visual_scanning_results = (
            self.visual_scanning.get_results() if isinstance(self.visual_scanning, VisualScanningEvent) else {}
        )
        fixation_results = self.fixation.get_results() if isinstance(self.fixation, FixationEvent) else {}
        smooth_pursuit_results = (
            self.smooth_pursuit.get_results() if isinstance(self.smooth_pursuit, SmoothPursuitEvent) else {}
        )

        if isinstance(self.data_object, EmptyData):
            head_velocity_norm = None
        else:
            head_velocity_norm = float(np.nanmean(self.data_object.head_velocity_norm))

        # Other results
        other_results = {
            "total_identified_ratio": [self.identified_ratio()],
            "total_unidentified_ratio": [self.unidentified_ratio()],
            "total_trial_duration": [self.data_object.trial_duration],
            "mean_head_velocity_norm": [head_velocity_norm],
        }

        # Concatenate all results
        result_dictionary = (
            blink_results
            | invalid_results
            | saccade_results
            | visual_scanning_results
            | fixation_results
            | smooth_pursuit_results
            | other_results
            | kwarg
        )
        result_data_frame = pd.DataFrame(result_dictionary)

        return result_data_frame
