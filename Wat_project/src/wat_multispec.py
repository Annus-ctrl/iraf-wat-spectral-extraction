import re
import numpy as np
from astropy.io import fits

# Open fits files 

def open_fits(file_name):
    hdul = fits.open(file_name)
    return hdul, hdul[0].header, hdul[0].data


def get_wat2_specs(header):
    wat2_cards = [str(header[k]).ljust(68) for k in header if k.startswith("WAT2_")]
    if not wat2_cards:
        return []
    wat2_text = " ".join(wat2_cards).replace('"', '').replace("'", "")
    return re.split(r"spec\d+\s*=", wat2_text)[1:]


def build_wavelength(numbers, n_pix):
    linear_flag = numbers[2]

    if linear_flag == '0':  # Linear
        start = float(numbers[3])
        delta = float(numbers[4])
        return start + delta * np.arange(n_pix)

    if linear_flag == '2':  # Non-linear
        try:
            return np.array(numbers[14:14 + n_pix], dtype=float)
        except Exception:
            return np.full(n_pix, np.nan)

    return np.arange(n_pix)


def is_wat_compatible(file_name):
    """Check if FITS file contains IRAF WAT multispec headers."""
    with fits.open(file_name) as hdul:
        return any(k.startswith("WAT2_") for k in hdul[0].header)


def check_multispec_linearity(file_name):
    """Print linear / non-linear status of each spectrum."""
    try:
        hdul, header, _ = open_fits(file_name)
        specs = get_wat2_specs(header)

        print(f"\nChecking linearity for: {file_name}\n")
        for spec in specs:
            numbers = spec.split()
            flag = numbers[2]
            status = {"0": "Linear", "2": "Non-linear"}.get(flag, f"Unknown ({flag})")
            print(f"Order {numbers[0]}: {status}")

        hdul.close()
    except Exception as e:
        print("ERROR:", e)


def get_basic_info(file_name):
    """
    Extract basic info from a WAT-compatible FITS file.
    """
    try:
        hdul, header, _ = open_fits(file_name)

        units = None
        for k in header:
            if k.startswith("WAT1_") and "units=" in str(header[k]):
                units = str(header[k]).split("units=")[1].split()[0].replace('"', '')
                break

        info = {
            "npixels": header.get("NAXIS1"),
            "n_spectra": header.get("NAXIS2", 1),
            "units": units
        }

        print(f"File: {file_name}")
        for k, v in info.items():
            print(f"{k}: {v}")

        hdul.close()
        return info

    except Exception as e:
        print("ERROR:", e)


def extract_wavebands(file_name):
    """
    Extract wavelength arrays for each spectrum in a multispec FITS file.
    """
    try:
        hdul, header, _ = open_fits(file_name)
        specs = get_wat2_specs(header)
        n_pix = header["NAXIS1"]

        wavebands = []
        for spec in specs:
            numbers = spec.split()
            wavebands.append(build_wavelength(numbers, n_pix))

        hdul.close()
        return wavebands

    except Exception as e:
        print("ERROR:", e)
        return []


def extract_wavelength_flux_table(file_name, debug=True):
    """
    Extract wavelength–flux tables for each spectrum.
    Returns a list of (wavelength, flux) arrays.
    """
    try:
        hdul, header, data = open_fits(file_name)
        specs = get_wat2_specs(header)
        n_pix = header["NAXIS1"]

        tables = []

        for i, spec in enumerate(specs):
            numbers = spec.split()
            wave = build_wavelength(numbers, n_pix)

            if data.ndim == 1:
                flux = data.copy()
            else:
                flux = data[i if len(specs) > 1 else 0].copy()

            if debug:
                print(f"\nSpectrum {i}")
                print("First 5 wavelengths:", wave[:5])
                print("First 5 flux values:", flux[:5])

            tables.append(np.column_stack((wave, flux)))

        hdul.close()
        return tables

    except Exception as e:
        print("ERROR:", e)
        return []
