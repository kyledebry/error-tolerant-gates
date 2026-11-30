"""Raw, corrected and error-detected marker styles of the logical-gate Bell-infidelity sweep panels."""

from config.style import logical_errorbar_style

STYLES = {
    "raw": dict(**logical_errorbar_style("raw"), label="Raw"),
    "corrected": dict(**logical_errorbar_style("corrected"), label="Corrected"),
    "detected": dict(**logical_errorbar_style("detected"), label="Error detected"),
}
