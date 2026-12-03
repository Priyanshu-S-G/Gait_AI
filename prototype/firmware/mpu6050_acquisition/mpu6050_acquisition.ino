/*
 * Gait Guard AI — Isolated MPU6050 64 Hz Inertial Acquisition Firmware
 * 
 * Hardware Target: ESP32 DevKit C V4 + MPU6050 6-Axis IMU
 * Wiring:
 *   - VCC -> 3.3V
 *   - GND -> GND
 *   - SDA -> GPIO 21
 *   - SCL -> GPIO 22
 *   - AD0 -> GND (Address 0x68) or 3.3V (Address 0x69)
 * 
 * Sampling Specifications:
 *   - Target Rate: 64 Hz (Period T = 15,625 microseconds)
 *   - Monotonic Microsecond Pacing via micros() accumulator
 *   - Accelerometer FSR: +/- 4g (Sensitivity: 8192 LSB/g)
 *   - Gyroscope FSR: +/- 500 deg/s (Sensitivity: 65.5 LSB/(deg/s))
 *   - Digital Low Pass Filter (DLPF): Mode 4 (~20 Hz accelerometer bandwidth)
 *     [Documented as an initial experimental setting matching ~1/3 of sampling rate]
 *   - Output Telemetry: $GG ASCII protocol with 8-bit XOR checksum over 115200 baud UART
 *   - Network: Wi-Fi and MQTT intentionally disabled to eliminate RTOS networking jitter
 * 
 * Reliability & Fault Handling:
 *   - Hardware I2C timeout configured via Wire.setTimeOut(25) to prevent bus hangs.
 *   - Non-blocking reconnection attempts if MPU6050 disconnects.
 *   - Sequence numbers increment strictly per successful read.
 *   - Missed sampling deadlines are exposed in telemetry field <missed_sched>.
 */

#include <Wire.h>

// -----------------------------------------------------------------------------
// Configuration & Constants
// -----------------------------------------------------------------------------
#define I2C_SDA_PIN 21
#define I2C_SCL_PIN 22
#define I2C_FREQ_HZ 400000  // Fast I2C (400 kHz) to keep read cycle < 400 us
#define I2C_TIMEOUT_MS 25   // Prevent indefinite bus lockup on disconnected sensor

// MPU6050 Register Map
#define MPU6050_ADDR_PRIMARY   0x68
#define MPU6050_ADDR_SECONDARY 0x69

#define REG_SMPLRT_DIV   0x19
#define REG_CONFIG       0x1A
#define REG_GYRO_CONFIG  0x1B
#define REG_ACCEL_CONFIG 0x1C
#define REG_INT_ENABLE   0x38
#define REG_ACCEL_XOUT_H 0x3B
#define REG_PWR_MGMT_1   0x6B
#define REG_WHO_AM_I     0x75

// Timing: 64 Hz -> 1,000,000 us / 64 = 15,625 us
const uint32_t SAMPLE_INTERVAL_US = 15625;

// Unit Scaling Factors
// +/- 4g -> 8192 LSB/g -> 1 LSB = 1000.0 / 8192.0 mg = 0.1220703125 mg
const float ACCEL_SCALE_MG = 1000.0f / 8192.0f;
// +/- 500 dps -> 65.5 LSB/(deg/s) -> 1 LSB = 1.0 / 65.5 deg/s = 0.01526717557 deg/s
const float GYRO_SCALE_DPS = 1.0f / 65.5f;

// -----------------------------------------------------------------------------
// State Variables
// -----------------------------------------------------------------------------
uint8_t mpuAddress = 0x00;
bool sensorDetected = false;

uint32_t sequenceNumber = 0;       // Increments strictly per transmitted reading
uint32_t nextSampleTimeUs = 0;     // Theoretical monotonic deadline
uint32_t lastSampleTimeUs = 0;     // Actual micros() timestamp of previous reading
uint32_t missedPeriodsTotal = 0;   // Cumulative scheduler missed periods on ESP32

uint32_t lastReconnectAttemptMs = 0;
const uint32_t RECONNECT_INTERVAL_MS = 1000;

// Reusable telemetry output buffer to avoid dynamic allocation in loop
char txBuffer[160];

// -----------------------------------------------------------------------------
// I2C Helper Functions
// -----------------------------------------------------------------------------
bool writeRegister(uint8_t addr, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(value);
  return (Wire.endTransmission() == 0);
}

uint8_t readRegister(uint8_t addr, uint8_t reg) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0xFF;
  Wire.requestFrom((int)addr, 1);
  return Wire.available() ? Wire.read() : 0xFF;
}

uint8_t detectSensorAddress() {
  // Probe 0x68
  Wire.beginTransmission(MPU6050_ADDR_PRIMARY);
  if (Wire.endTransmission() == 0) {
    uint8_t who = readRegister(MPU6050_ADDR_PRIMARY, REG_WHO_AM_I);
    if (who == 0x68 || who == 0x72 || who == 0x70) {
      return MPU6050_ADDR_PRIMARY;
    }
  }

  // Probe 0x69
  Wire.beginTransmission(MPU6050_ADDR_SECONDARY);
  if (Wire.endTransmission() == 0) {
    uint8_t who = readRegister(MPU6050_ADDR_SECONDARY, REG_WHO_AM_I);
    if (who == 0x68 || who == 0x72 || who == 0x70) {
      return MPU6050_ADDR_SECONDARY;
    }
  }

  return 0x00;
}

bool configureMPU6050(uint8_t addr) {
  // 1. Wake up MPU6050 (clear sleep bit in PWR_MGMT_1, set clock source to PLL with X gyro ref)
  if (!writeRegister(addr, REG_PWR_MGMT_1, 0x01)) return false;
  delay(10);

  // 2. Set DLPF (Digital Low Pass Filter) to Mode 4
  // Mode 4: Accel BW = 21 Hz (delay 8.5 ms), Gyro BW = 20 Hz (delay 8.3 ms), Fs = 1 kHz
  // Documented as initial experimental setting for anti-aliasing around ~20 Hz
  if (!writeRegister(addr, REG_CONFIG, 0x04)) return false;

  // 3. Sample Rate Divider: 1 kHz internal update
  if (!writeRegister(addr, REG_SMPLRT_DIV, 0x00)) return false;

  // 4. Gyroscope Configuration: +/- 500 deg/s (FS_SEL = 1 -> bits [4:3] = 01 -> 0x08)
  if (!writeRegister(addr, REG_GYRO_CONFIG, 0x08)) return false;

  // 5. Accelerometer Configuration: +/- 4g (AFS_SEL = 1 -> bits [4:3] = 01 -> 0x08)
  if (!writeRegister(addr, REG_ACCEL_CONFIG, 0x08)) return false;

  return true;
}

bool tryInitializeSensor() {
  mpuAddress = detectSensorAddress();
  if (mpuAddress == 0x00) return false;
  if (!configureMPU6050(mpuAddress)) return false;
  return true;
}

// -----------------------------------------------------------------------------
// Checksum Calculation
// -----------------------------------------------------------------------------
uint8_t calculateChecksum(const char* payload) {
  uint8_t xorSum = 0;
  // Calculate XOR checksum of all characters after '$' up to '*'
  for (size_t i = 0; payload[i] != '\0' && payload[i] != '*'; i++) {
    if (payload[i] == '$') continue;
    xorSum ^= (uint8_t)payload[i];
  }
  return xorSum;
}

// -----------------------------------------------------------------------------
// Setup
// -----------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 2000) {}

  Serial.println("\n# ========================================================");
  Serial.println("# Gait Guard AI — MPU6050 64 Hz Acquisition Node");
  Serial.println("# ========================================================");

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, I2C_FREQ_HZ);
  Wire.setTimeOut(I2C_TIMEOUT_MS);
  delay(100);

  // Initial detection attempt
  if (tryInitializeSensor()) {
    Serial.printf("# [OK] MPU6050 detected and initialized at address: 0x%02X\n", mpuAddress);
    Serial.println("# [OK] Configuration: Accel +/-4g, Gyro +/-500dps, DLPF Mode 4 (20Hz)");
    sensorDetected = true;
  } else {
    Serial.println("# [WARN] MPU6050 not detected at startup. Will attempt non-blocking reconnect.");
    sensorDetected = false;
  }

  Serial.println("# Telemetry format: $GG,<seq>,<time_us>,<dt_us>,<missed_sched>,<ax_mg>,<ay_mg>,<az_mg>,<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>*<CS>");
  Serial.println("# Target sampling rate: 64 Hz (interval: 15625 us)");
  Serial.println("# ========================================================");

  nextSampleTimeUs = micros() + SAMPLE_INTERVAL_US;
  lastSampleTimeUs = micros();
}

// -----------------------------------------------------------------------------
// Main Loop — Non-blocking 64 Hz Monotonic Scheduling & Fault Recovery
// -----------------------------------------------------------------------------
void loop() {
  uint32_t nowUs = micros();

  // If sensor is not connected, perform non-blocking periodic reconnection attempts
  if (!sensorDetected) {
    if (millis() - lastReconnectAttemptMs >= RECONNECT_INTERVAL_MS) {
      lastReconnectAttemptMs = millis();
      if (tryInitializeSensor()) {
        Serial.printf("# [RECONNECTED] MPU6050 detected at address: 0x%02X\n", mpuAddress);
        sensorDetected = true;
        nextSampleTimeUs = micros() + SAMPLE_INTERVAL_US;
        lastSampleTimeUs = micros();
      }
    }
    return;
  }

  // Check if sample period reached using monotonic time subtraction
  if ((int32_t)(nowUs - nextSampleTimeUs) >= 0) {
    uint32_t actualDtUs = (lastSampleTimeUs > 0) ? (nowUs - lastSampleTimeUs) : SAMPLE_INTERVAL_US;
    
    // Detect if the scheduler slipped past one or more sample periods
    uint32_t elapsedSinceTarget = nowUs - nextSampleTimeUs;
    if (elapsedSinceTarget >= SAMPLE_INTERVAL_US) {
      uint32_t missedPeriods = elapsedSinceTarget / SAMPLE_INTERVAL_US;
      missedPeriodsTotal += missedPeriods;
      // Resynchronize target to maintain true phase without burst cascading
      nextSampleTimeUs += missedPeriods * SAMPLE_INTERVAL_US;
    }
    nextSampleTimeUs += SAMPLE_INTERVAL_US;
    lastSampleTimeUs = nowUs;

    // Burst read 14 bytes from MPU6050
    // Registers: 0x3B (ACCEL_XOUT_H) through 0x48 (GYRO_ZOUT_L)
    Wire.beginTransmission(mpuAddress);
    Wire.write(REG_ACCEL_XOUT_H);
    if (Wire.endTransmission(false) != 0) {
      Serial.println("# [ERROR] I2C read transmission failed. Sensor disconnected?");
      sensorDetected = false;
      return;
    }

    uint8_t bytesRead = Wire.requestFrom((int)mpuAddress, 14);
    if (bytesRead == 14) {
      int16_t rawAx = (Wire.read() << 8) | Wire.read();
      int16_t rawAy = (Wire.read() << 8) | Wire.read();
      int16_t rawAz = (Wire.read() << 8) | Wire.read();
      int16_t rawTemp = (Wire.read() << 8) | Wire.read();
      int16_t rawGx = (Wire.read() << 8) | Wire.read();
      int16_t rawGy = (Wire.read() << 8) | Wire.read();
      int16_t rawGz = (Wire.read() << 8) | Wire.read();

      // Convert to physical units:
      // Accel: milli-g (mg)
      float axMg = rawAx * ACCEL_SCALE_MG;
      float ayMg = rawAy * ACCEL_SCALE_MG;
      float azMg = rawAz * ACCEL_SCALE_MG;

      // Gyro: degrees per second (deg/s)
      float gxDps = rawGx * GYRO_SCALE_DPS;
      float gyDps = rawGy * GYRO_SCALE_DPS;
      float gzDps = rawGz * GYRO_SCALE_DPS;

      // Temp: deg C (formula from MPU6050 datasheet: Temp_degC = (rawTemp / 340.0) + 36.53)
      float tempC = (rawTemp / 340.0f) + 36.53f;

      // Construct $GG payload body (without checksum)
      // Format: $GG,<seq>,<time_us>,<dt_us>,<missed_sched>,<ax_mg>,<ay_mg>,<az_mg>,<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>
      int len = snprintf(txBuffer, sizeof(txBuffer),
        "$GG,%lu,%lu,%lu,%lu,%.1f,%.1f,%.1f,%.2f,%.2f,%.2f,%.1f",
        sequenceNumber, nowUs, actualDtUs, missedPeriodsTotal,
        axMg, ayMg, azMg,
        gxDps, gyDps, gzDps,
        tempC
      );

      // Compute XOR checksum
      uint8_t cs = calculateChecksum(txBuffer);

      // Append *<checksum>\r\n
      snprintf(txBuffer + len, sizeof(txBuffer) - len, "*%02X\r\n", cs);

      // Non-blocking serial write
      Serial.print(txBuffer);

      sequenceNumber++;
    } else {
      Serial.println("# [ERROR] Incomplete I2C burst read");
      sensorDetected = false;
    }
  }
}
