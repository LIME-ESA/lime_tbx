"""
This module acts as an interface/adapter with NASA's SPICE software.
This is done through multiple abstraction and adaptation layers:
`spice_adapter` (this module) -> `spicedmoon` -> `spiceypy` -> SPICE

It exports the following classes:
    * ISPICEAdapter - Interface that contains the methods of this module.
    * SPICEAdapter - Class that implements the methods exported by this module.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Union, Tuple, Callable

import spicedmoon
import numpy as np

from lime_tbx.common import datatypes


class ISPICEAdapter(ABC):
    """Interface that contains the methods of this module.

    It exports the following functions:
        * get_moon_data_from_earth() - Calculate lunar data for a position on earth
            surface at a concrete datetime.
        * get_moon_datas_from_rectangular_multiple() - Calculate lunar data for some
            rectangular coordinates from Earth or Moon.
        * to_rectangular_multiple() - Transforms planetographic coordinates to rectangular coordinates.
        * to_planetographic_multiple() - Transforms multiple rectangular coordinates
            to planetographic coordinates.
    """

    @staticmethod
    @abstractmethod
    def get_moon_data_from_earth(
        latitude: float,
        longitude: float,
        altitude: float,
        dt: Union[datetime, List[datetime]],
        kernels_path: datatypes.KernelsPath,
        source_frame: str = "J2000",
    ) -> Union[datatypes.MoonData, List[datatypes.MoonData]]:
        """
        Calculate lunar data for a position on earth surface at a concrete datetime.

        Parameters
        ----------
        latitude: float
            Geographic latitude in decimal degrees.
        longitude: float
            Geographic longitude in decimal degrees.
        altitude: float
            Altitude over the sea level in meters.
        dt: datetime | list of datetimes
            Time or time series at which the lunar data will be calculated.
        kernels_path: str
            Path where the needed SPICE kernels are located.
            The user must have write access to that directory.
        source_frame: str
            Source frame from which to transform the xyz coordinates.
            By default J2000, but it can be others like MOON_ME or ITRF93.

        Returns
        -------
        md: MoonData | list of MoonData
            Lunar data for the given parameters. If the parameter dt was a list,
            this will be a list. Otherwise not.
        """
        pass

    @staticmethod
    def get_moon_datas_from_rectangular_multiple(
        xyzs: List[Tuple[float, float, float]],
        dts: List[datetime],
        kernels_path: datatypes.KernelsPath,
        source_frame: str = "J2000",
    ) -> List[datatypes.MoonData]:
        """
        Calculate lunar data for the given rectangular coordinates.
        Faster execution for some cases

        Parameters
        ----------
        xyzs: list of tuple of three floats
            Rectangular coordinates in meters
        dts: List of datetime
            Datetimes of each position of those xyzs
        kernels_path: KernelsPath
            Information about the SPICE kernels location
        source_frame: str
            Source frame from which to transform the xyz coordinates.
            By default J2000, but it can be something like 'MOON_ME' if the coordinates are lunar.

        Returns:
        --------
        list of MoonData
            Lunar data for the given parameters.
        """
        pass

    @staticmethod
    @abstractmethod
    def to_rectangular_same_frame(
        latlonheights: List[Tuple[float, float, float]],
        body: str,
        kernels_path: str,
    ) -> List[Tuple[float, float, float]]:
        """Transforms planetographic coordinates to rectangular coordinates in the same frame.

        Parameters
        ----------
        latlonheights: list of tuple of floats
            Latitude and longitude in degrees, height in meters.
        body: str
            Name of the body. For example 'MOON' or 'EARTH'.
        kernels_path: str
            Path to the directory of the main kernels.

        Returns
        -------
        xyzs: list of tuples of 3 floats
            Rectangular coordinates in meters
        """
        pass

    @staticmethod
    def to_rectangular_multiple(
        latlonheights: List[Tuple[float, float, float]],
        body: str,
        kernels_path: str,
        datetimes: List[datetime],
        source_frame: str = "IAU_EARTH",
        target_frame: str = "J2000",
    ) -> List[Tuple[float, float, float]]:
        """Transforms planetographic coordinates to rectangular coordinates.

        Parameters
        ----------
        latlonheights: list of tuple of floats
            Latitude and longitude in degrees, height in meters.
        body: str
            Name of the body. For example 'MOON' or 'EARTH'.
        kernels_path: str
            Path to the directory of the main kernels.
        datetimes: list of datetime
            Datetimes of the positions
        source_frame: str
            Reference frame of the planetographic coordinates
        target_frame: str
            Reference frame of the rectangular coordinates

        Returns
        -------
        xyzs: list of tuples of 3 floats
            Rectangular coordinates in meters
        """
        pass

    @staticmethod
    @abstractmethod
    def to_planetographic_same_frame(
        xyz_list: List[Tuple[float]],
        body: str,
        kernels_path: str,
    ) -> List[Tuple[float, float, float]]:
        """Transforms multiple rectangular coordinates to planetographic coordinates in the same ref frame.

        Parameters
        ----------
        xyz_list: list of tuples of 3 floats
            List of xyz coordinates in meters.
        body: str
            Name of the body. For example 'MOON' or 'EARTH'.
        kernels_path: str
            Path to the directory of the main kernels.

        Returns
        -------
        llhs: list of tuples of 3 floats
            List of planetographic coordinates, in lat (deg), lon (deg), alt (meters) form.
        """
        pass

    @staticmethod
    @abstractmethod
    def to_planetographic_multiple(
        xyz_list: List[Tuple[float]],
        body: str,
        kernels_path: str,
        datetimes: List[datetime],
        source_frame: str = "J2000",
        target_frame: str = "IAU_EARTH",
    ) -> List[Tuple[float, float, float]]:
        """Transforms multiple rectangular coordinates to planetographic coordinates.

        Parameters
        ----------
        xyz_list: list of tuples of 3 floats
            List of xyz coordinates in meters.
        body: str
            Name of the body. For example 'MOON' or 'EARTH'.
        kernels_path: str
            Path to the directory of the main kernels.
        datetimes: list of datetime
            Datetimes of the positions
        source_frame: str
            Reference frame of the rectangular coordinates
        target_frame: str
            Reference frame of the planetographic coordinates

        Returns
        -------
        llhs: list of tuples of 3 floats
            List of planetographic coordinates, in lat (deg), lon (deg), alt (meters) form.
        """
        pass

    @staticmethod
    @abstractmethod
    def get_solar_moon_datas(
        dts: List[datetime],
        kernels_path: str,
    ):
        """
        Obtain solar selenographic coordinates of at multiple times.

        times : list of str | list of datetime
            Times at which the lunar data will be calculated.
            If they are str, they must be in a valid UTC format allowed by SPICE, such as
            %Y-%m-%d %H:%M:%S.
            If they are datetimes they must be timezone aware, or they will be understood
            as computer local time.
        kernels_path : str
            Path where the SPICE kernels are stored
        """
        pass


class SPICEAdapter(ISPICEAdapter):
    """Class that implements the methods of this module.

    It exports the following functions:
        * get_moon_data_from_earth() - Calculate lunar data for a position on earth
            surface at a concrete datetime.
        * get_moon_data_from_moon() - Calculate lunar data for a position on moon's
            surface at a concrete datetime.
        * to_rectangular_multiple() - Transforms planetographic coordinates to rectangular coordinates.
        * to_planetographic_multiple() - Transforms multiple rectangular coordinates
            to planetographic coordinates.
    """

    @staticmethod
    def _get_moon_data_from_callback(
        latitude: float,
        longitude: float,
        altitude: float,
        dt: Union[datetime, List[datetime]],
        kernels_path: datatypes.KernelsPath,
        source_frame: str,
        target_frame: str,
        callback: Callable,
    ) -> Union[datatypes.MoonData, List[datatypes.MoonData]]:
        was_list = True
        if not isinstance(dt, list):
            was_list = False
            dt = [dt]
        mds = callback(
            latitude,
            longitude,
            altitude,
            dt,
            kernels_path.main_kernels_path,
            True,
            target_frame,
            custom_kernel_path=kernels_path.custom_kernel_path,
            ignore_bodvrd=False,
            source_frame=source_frame,
            target_frame=target_frame,
        )
        mds2 = []
        for md in mds:
            md2 = datatypes.MoonData(
                md.dist_sun_moon_au,
                md.dist_obs_moon,
                md.lon_sun_rad,
                md.lat_obs,
                md.lon_obs,
                abs(md.mpa_deg),
                md.mpa_deg,
            )
            mds2.append(md2)
        if not was_list:
            mds2 = mds2[0]
        return mds2

    @staticmethod
    def get_moon_data_from_earth(
        latitude: float,
        longitude: float,
        altitude: float,
        dt: Union[datetime, List[datetime]],
        kernels_path: datatypes.KernelsPath,
        source_frame: str = "J2000",
    ) -> Union[datatypes.MoonData, List[datatypes.MoonData]]:
        waslist = True
        xyzs = []
        if not isinstance(dt, list) and not isinstance(dt, np.ndarray):
            dt = [dt]
            waslist = False
        llhs = [(latitude, longitude, altitude) for _ in dt]
        xyzs = SPICEAdapter.to_rectangular_multiple(
            llhs,
            "EARTH",
            kernels_path.main_kernels_path,
            dt,
        )
        mda = SPICEAdapter.get_moon_datas_from_rectangular_multiple(
            xyzs,
            dt,
            kernels_path,
            source_frame,
        )
        if not waslist:
            mda = mda[0]
        return mda

    @staticmethod
    def get_moon_datas_from_rectangular_multiple(
        xyzs: List[Tuple[float, float, float]],
        dts: List[datetime],
        kernels_path: datatypes.KernelsPath,
        source_frame: str = "J2000",
    ) -> List[datatypes.MoonData]:
        # if source_frame = 'MOON_ME' or contains 'MOON' its from MOON
        xyzs = [(x / 1000, y / 1000, z / 1000) for x, y, z in xyzs]
        times = list(map(lambda dt: dt.strftime("%Y-%m-%d %H:%M:%S"), dts))
        mds = spicedmoon.get_moon_datas_xyzs(
            xyzs,
            times,
            kernels_path.main_kernels_path,
            source_frame,
            intercept_ellipsoid=False,
        )
        return [
            datatypes.MoonData(
                md.dist_sun_moon_au,
                md.dist_obs_moon,
                md.lon_sun_rad,
                md.lat_obs,
                md.lon_obs,
                abs(md.mpa_deg),
                md.mpa_deg,
            )
            for md in mds
        ]

    @staticmethod
    def to_rectangular_same_frame(
        latlonheights: List[Tuple[float, float, float]],
        body: str,
        kernels_path: str,
    ):  # h in meters
        llh_list = [(l[0], l[1], l[2]/1000) for l in latlonheights]
        xyz_list = spicedmoon.to_rectangular_same_frame(llh_list, body, kernels_path)
        xyz_list = list(map(lambda n: n * 1000, xyz_list))
        return xyz_list

    @staticmethod
    def to_rectangular_multiple(
        latlonheights: List[Tuple[float, float, float]],
        body: str,
        kernels_path: str,
        datetimes: List[datetime],
        source_frame: str = "IAU_EARTH",
        target_frame: str = "J2000",
    ):  # h in meters
        llh_list = [(l[0], l[1], l[2]/1000) for l in latlonheights]
        xyz_list = spicedmoon.to_rectangular_multiple(llh_list, body, datetimes, kernels_path, source_frame, target_frame)
        xyz_list = list(map(lambda n: n * 1000, xyz_list))
        return xyz_list

    @staticmethod
    def to_planetographic_same_frame(
        xyz_list: List[Tuple[float]],
        body: str,
        kernels_path: str,
    ):
        xyz_list = [tuple(map(lambda n: n/1000, xyz)) for xyz in xyz_list]
        llh_list = spicedmoon.to_planetographic_same_frame(xyz_list, body, kernels_path)
        llh_list = [[llh[0], llh[1], llh[2]*1000] for llh in llh_list]
        return llh_list

    @staticmethod
    def to_planetographic_multiple(
        xyz_list: List[Tuple[float]],
        body: str,
        kernels_path: str,
        datetimes: List[datetime],
        source_frame: str = "J2000",
        target_frame: str = "IAU_EARTH",
    ):  # in meters
        xyz_list = [tuple(map(lambda n: n/1000, xyz)) for xyz in xyz_list]
        llh_list = spicedmoon.to_planetographic_multiple(xyz_list, body, datetimes, kernels_path, source_frame, target_frame)
        llh_list = [[llh[0], llh[1], llh[2]*1000] for llh in llh_list]
        return llh_list

    @staticmethod
    def get_solar_moon_datas(
        dts: List[datetime],
        kernels_path: str,
    ):
        return spicedmoon.get_sun_moon_datas(dts, kernels_path)
