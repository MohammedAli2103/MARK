"""
Technical Documentation and Hardware Reference Resolver for Mark.
Prioritizes official manufacturer documentation, datasheets, standard specifications,
and official language/framework references.
Distinguishes exact hardware variants and prevents cross-model conflation.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class HardwareSpec:
    canonical_name: str
    family: str
    manufacturer: str
    core: str
    max_freq_mhz: int
    flash_kb: str
    sram_kb: str
    key_features: List[str]
    official_doc_domain: str
    reference_manual: str
    official_sources: List[str] = field(default_factory=list)


# Verified knowledge baseline for common embedded targets
AUTHORITATIVE_MCU_SPECS: Dict[str, HardwareSpec] = {
    "stm32f407": HardwareSpec(
        canonical_name="STM32F407VG / STM32F407",
        family="STM32F4 High-Performance",
        manufacturer="STMicroelectronics",
        core="ARM Cortex-M4 with single-precision FPU and DSP instructions",
        max_freq_mhz=168,
        flash_kb="512 KB to 1024 KB",
        sram_kb="192 KB (128 KB SRAM + 64 KB CCM RAM)",
        key_features=[
            "Ethernet MAC 10/100 with IEEE 1588v2",
            "USB 2.0 OTG FS/HS",
            "FSMC memory controller (supports SRAM, PSRAM, NOR, NAND)",
            "3x 12-bit ADCs (up to 24 channels, 2.4 MSPS / 7.2 MSPS interleaved)",
            "2x 12-bit DACs",
            "Up to 14 timers (including 2x 32-bit timers TIM2/TIM5)",
            "Camera interface (DCMI)",
            "Crypto/hash processor (on F417)",
        ],
        official_doc_domain="st.com",
        reference_manual="RM0090 (STM32F405/415, STM32F407/417, STM32F427/437 and STM32F429/439)",
        official_sources=[
            "https://www.st.com/en/microcontrollers-microprocessors/stm32f407-417.html",
            "https://www.st.com/resource/en/reference_manual/rm0090-stm32f405415-stm32f407417-stm32f427437-and-stm32f429439-advanced-armbased-32bit-mcus-stmicroelectronics.pdf",
        ],
    ),
    "stm32f103": HardwareSpec(
        canonical_name="STM32F103 (Blue Pill / Mainstream)",
        family="STM32F1 Mainstream",
        manufacturer="STMicroelectronics",
        core="ARM Cortex-M3 (no FPU)",
        max_freq_mhz=72,
        flash_kb="64 KB to 128 KB (Medium-density) / up to 512 KB",
        sram_kb="20 KB",
        key_features=[
            "USB 2.0 Full-Speed device",
            "CAN 2.0B active",
            "2x 12-bit ADCs (up to 16 channels, 1.0 MSPS)",
            "Up to 4 timers (TIM1-TIM4)",
            "No Ethernet MAC, no hardware FPU",
        ],
        official_doc_domain="st.com",
        reference_manual="RM0008 (STM32F101xx, STM32F102xx, STM32F103xx, STM32F105xx and STM32F107xx)",
        official_sources=[
            "https://www.st.com/en/microcontrollers-microprocessors/stm32f103.html",
        ],
    ),
    "esp32": HardwareSpec(
        canonical_name="ESP32 (Original / Dual-Core)",
        family="ESP32 Series",
        manufacturer="Espressif Systems",
        core="Xtensa dual-core 32-bit LX6 microprocessor",
        max_freq_mhz=240,
        flash_kb="External SPI Flash (typically 4 MB to 16 MB)",
        sram_kb="520 KB internal SRAM",
        key_features=[
            "Wi-Fi 802.11 b/g/n (up to 150 Mbps)",
            "Bluetooth v4.2 BR/EDR and BLE",
            "Ultra-Low Power (ULP) coprocessor",
            "Touch sensors, Hall sensor, ADC, DAC, PWM",
            "Crypto hardware accelerators (AES, SHA-2, RSA, ECC)",
        ],
        official_doc_domain="espressif.com",
        reference_manual="ESP32 Technical Reference Manual",
        official_sources=[
            "https://docs.espressif.com/projects/esp-idf/en/latest/esp32/",
        ],
    ),
    "esp32-s3": HardwareSpec(
        canonical_name="ESP32-S3 (AI & Vector Acceleration)",
        family="ESP32-S Series",
        manufacturer="Espressif Systems",
        core="Xtensa dual-core 32-bit LX7 with vector instructions (AI acceleration)",
        max_freq_mhz=240,
        flash_kb="External SPI / Octal Flash (up to 1 GB)",
        sram_kb="512 KB internal SRAM + 384 KB ROM",
        key_features=[
            "Wi-Fi 802.11 b/g/n + Bluetooth 5 (LE) with Long Range",
            "Vector instructions for neural networks and machine learning",
            "USB-OTG Full-Speed",
            "45 programmable GPIOs",
            "LCD and Camera interface",
        ],
        official_doc_domain="espressif.com",
        reference_manual="ESP32-S3 Technical Reference Manual",
        official_sources=[
            "https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/",
        ],
    ),
}


class TechnicalDocsResolver:
    """Detects technical domains and constructs queries prioritizing official documentation."""

    OFFICIAL_DOMAINS = {
        "python": "docs.python.org",
        "javascript": "developer.mozilla.org",
        "c": "en.cppreference.com",
        "cpp": "en.cppreference.com",
        "rust": "doc.rust-lang.org",
        "stm32": "st.com",
        "esp32": "espressif.com",
        "linux": "kernel.org",
    }

    def detect_hardware_mcu(self, text: str) -> Optional[HardwareSpec]:
        """Detects if a specific microcontroller model is requested."""
        clean = text.lower()
        if "stm32f407" in clean or "f407" in clean:
            return AUTHORITATIVE_MCU_SPECS["stm32f407"]
        elif "stm32f103" in clean or "f103" in clean:
            return AUTHORITATIVE_MCU_SPECS["stm32f103"]
        elif "esp32-s3" in clean or "esp32s3" in clean:
            return AUTHORITATIVE_MCU_SPECS["esp32-s3"]
        elif "esp32" in clean:
            return AUTHORITATIVE_MCU_SPECS["esp32"]
        return None

    def construct_authoritative_query(self, user_prompt: str) -> Tuple[str, Optional[str]]:
        """
        Builds a focused query targeting official documentation.
        Returns (optimized_query, official_domain_filter).
        """
        clean = user_prompt.strip()
        mcu = self.detect_hardware_mcu(clean)

        if mcu:
            # Focus on official ST/Espressif documentation and reference manual
            query = f"{mcu.canonical_name} {clean}"
            return query, mcu.official_doc_domain

        # Language / framework detection
        for key, domain in self.OFFICIAL_DOMAINS.items():
            if re.search(r"\b" + re.escape(key) + r"\b", clean, re.I):
                return clean, domain

        return clean, None

    def get_grounded_spec_context(self, text: str) -> str:
        """Returns verified hardware specification context to prevent hallucinated chip specs."""
        mcu = self.detect_hardware_mcu(text)
        if not mcu:
            return ""

        features_bullet = "\n".join([f"  - {f}" for f in mcu.key_features])
        sources_bullet = "\n".join([f"  - [{mcu.reference_manual}]({u})" for u in mcu.official_sources])

        extra_arch_spec = ""
        if "stm32f407" in mcu.canonical_name.lower():
            extra_arch_spec = (
                "\n<stm32f4_gpio_register_architecture reference=\"STMicroelectronics RM0090 Section 8.4\">\n"
                "OFFICIAL GPIO REGISTER SPECIFICATIONS:\n"
                "- GPIOx_MODER: Port mode register (2 bits/pin: 00=Input, 01=General Purpose Output, 10=Alternate Function, 11=Analog).\n"
                "- GPIOx_OTYPER: Output type register (1 bit/pin: 0=Output push-pull, 1=Output open-drain).\n"
                "- GPIOx_OSPEEDR: Output speed register (2 bits/pin: 00=Low speed 2MHz, 01=Medium speed 25MHz, 10=Fast speed 50MHz, 11=High speed 100MHz on 30pF).\n"
                "- GPIOx_PUPDR: Pull-up/pull-down register (2 bits/pin: 00=No pull-up/pull-down, 01=Pull-up, 10=Pull-down).\n"
                "- GPIOx_IDR: Input data register (read-only, bits 0-15 reflect pin input logic levels).\n"
                "- GPIOx_ODR: Output data register (read/write, bits 0-15 set output logic levels).\n"
                "- GPIOx_BSRR: Bit set/reset register (32-bit atomic: Bits 0-15 BSy set pin y by writing 1; Bits 16-31 BRy reset pin y by writing 1. Writing 0 has no action. Bit values 1 and 2 do NOT mean set and reset).\n"
                "- GPIOx_LCKR: Port configuration lock register (locks MODER, OTYPER, OSPEEDR, PUPDR, AFR).\n"
                "- GPIOx_AFR[0] (AFRL, pins 0-7) and GPIOx_AFR[1] (AFRH, pins 8-15): 4 bits/pin for selecting AF0 through AF15.\n\n"
                "CRITICAL STM32F4 DISTINCTION:\n"
                "- GPIOx_CRL and GPIOx_CRH exist ONLY in older STM32F1 (RM0008). They DO NOT exist on STM32F4 (RM0090). Never mention CRL or CRH for STM32F4.\n\n"
                "STANDARD STM32F4-DISCOVERY PIN ASSIGNMENTS & DEBUG WARNINGS:\n"
                "- User LEDs are on GPIOD: PD12 (Green), PD13 (Orange), PD14 (Red), PD15 (Blue).\n"
                "- AHB1 Clock Enable: __HAL_RCC_GPIOD_CLK_ENABLE() or RCC->AHB1ENR |= RCC_AHB1ENR_GPIODEN.\n"
                "- DEBUGGER PIN WARNING: PA13 is SWDIO and PA14 is SWCLK (Serial Wire Debug). Never configure PA13 or PA14 as general LED outputs, as doing so permanently severs the active hardware debug connection.\n"
                "</stm32f4_gpio_register_architecture>\n"
            )

        return (
            f"<authoritative_hardware_spec model=\"{mcu.canonical_name}\">\n"
            f"Manufacturer: {mcu.manufacturer}\n"
            f"Family: {mcu.family}\n"
            f"CPU Core: {mcu.core}\n"
            f"Max Operating Frequency: {mcu.max_freq_mhz} MHz\n"
            f"Flash Memory: {mcu.flash_kb}\n"
            f"SRAM: {mcu.sram_kb}\n"
            f"Reference Manual: {mcu.reference_manual}\n"
            f"Authoritative Features:\n{features_bullet}\n"
            f"Official Documentation:\n{sources_bullet}\n"
            f"{extra_arch_spec}"
            f"RULE: Use only these exact specifications for {mcu.canonical_name}. Do NOT conflate with other variants.\n"
            f"</authoritative_hardware_spec>"
        )


technical_docs_resolver = TechnicalDocsResolver()
