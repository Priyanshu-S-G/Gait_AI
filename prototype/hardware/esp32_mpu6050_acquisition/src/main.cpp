
#include <Arduino.h>
#include <Wire.h>
#include <math.h>

// ============================================================
// GAIT GUARD AI — PHYSICAL MPU6050 ACQUISITION NODE
// ESP32 DevKit + MPU6050 GY-521
// ============================================================

// Hardware
#define I2C_SDA_PIN 21
#define I2C_SCL_PIN 22
#define MPU6050_ADDR 0x68

// I2C configuration — matches validated diagnostic firmware
#define I2C_FREQ_HZ 400000
#define I2C_TIMEOUT_MS 25

// MPU6050 registers
#define REG_SMPLRT_DIV   0x19
#define REG_CONFIG       0x1A
#define REG_GYRO_CONFIG  0x1B
#define REG_ACCEL_CONFIG 0x1C
#define REG_ACCEL_XOUT_H 0x3B
#define REG_PWR_MGMT_1   0x6B

// Sampling
static const uint32_t SAMPLE_INTERVAL_US = 15625;
static const uint32_t RECONNECT_INTERVAL_MS = 1000;

// Sensor scales
// Accelerometer +/-4g: 8192 LSB/g
// Gyroscope +/-500 dps: 65.5 LSB/(degree/second)
static const float ACCEL_SCALE_MG = 1000.0f / 8192.0f;
static const float GYRO_SCALE_DPS = 1.0f / 65.5f;

// Runtime state
bool sensorDetected = false;

uint32_t sequenceNumber = 0;
uint32_t nextSampleTimeUs = 0;
uint32_t lastSampleTimeUs = 0;
uint32_t missedPeriodsTotal = 0;
uint32_t lastReconnectAttemptMs = 0;

char txBuffer[160];

// ============================================================
// I2C REGISTER OPERATIONS
// ============================================================

bool writeRegister(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(reg);
    Wire.write(value);

    return Wire.endTransmission() == 0;
}

bool readIMU(
    int16_t &ax,
    int16_t &ay,
    int16_t &az,
    int16_t &temperature,
    int16_t &gx,
    int16_t &gy,
    int16_t &gz
) {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(REG_ACCEL_XOUT_H);

    if (Wire.endTransmission(false) != 0) {
        return false;
    }

    uint8_t received = Wire.requestFrom(
        (uint8_t)MPU6050_ADDR,
        (uint8_t)14,
        (uint8_t)true
    );

    if (received != 14) {
        while (Wire.available()) {
            Wire.read();
        }
        return false;
    }

    ax = (int16_t)((Wire.read() << 8) | Wire.read());
    ay = (int16_t)((Wire.read() << 8) | Wire.read());
    az = (int16_t)((Wire.read() << 8) | Wire.read());

    temperature = (int16_t)((Wire.read() << 8) | Wire.read());

    gx = (int16_t)((Wire.read() << 8) | Wire.read());
    gy = (int16_t)((Wire.read() << 8) | Wire.read());
    gz = (int16_t)((Wire.read() << 8) | Wire.read());

    return true;
}

// ============================================================
// SENSOR INITIALIZATION
// ============================================================

bool configureMPU6050() {

    // Confirm I2C acknowledgement.
    Wire.beginTransmission(MPU6050_ADDR);

    if (Wire.endTransmission() != 0) {
        return false;
    }

    // Wake sensor — same setting as validated diagnostic firmware.
    if (!writeRegister(REG_PWR_MGMT_1, 0x00)) {
        return false;
    }

    delay(100);

    // Accelerometer +/-4g.
    if (!writeRegister(REG_ACCEL_CONFIG, 0x08)) {
        return false;
    }

    // Gyroscope +/-500 degrees/second.
    if (!writeRegister(REG_GYRO_CONFIG, 0x08)) {
        return false;
    }

    // DLPF mode 4.
    if (!writeRegister(REG_CONFIG, 0x04)) {
        return false;
    }

    // Sample-rate divider = 0.
    if (!writeRegister(REG_SMPLRT_DIV, 0x00)) {
        return false;
    }

    return true;
}

bool tryInitializeSensor() {

    if (!configureMPU6050()) {
        return false;
    }

    // Verify actual burst acquisition before declaring ready.
    int16_t ax, ay, az, temp, gx, gy, gz;

    if (!readIMU(ax, ay, az, temp, gx, gy, gz)) {
        return false;
    }

    return true;
}

// ============================================================
// TELEMETRY CHECKSUM
// ============================================================

uint8_t calculateChecksum(const char *payload) {

    uint8_t checksum = 0;

    for (size_t i = 0;
         payload[i] != '\0' && payload[i] != '*';
         i++) {

        if (payload[i] != '$') {
            checksum ^= (uint8_t)payload[i];
        }
    }

    return checksum;
}

// ============================================================
// TELEMETRY OUTPUT
// ============================================================

void transmitSample(
    uint32_t timestampUs,
    uint32_t dtUs,
    int16_t rawAx,
    int16_t rawAy,
    int16_t rawAz,
    int16_t rawTemp,
    int16_t rawGx,
    int16_t rawGy,
    int16_t rawGz
) {

    float axMg = rawAx * ACCEL_SCALE_MG;
    float ayMg = rawAy * ACCEL_SCALE_MG;
    float azMg = rawAz * ACCEL_SCALE_MG;

    float gxDps = rawGx * GYRO_SCALE_DPS;
    float gyDps = rawGy * GYRO_SCALE_DPS;
    float gzDps = rawGz * GYRO_SCALE_DPS;

    float tempC = (rawTemp / 340.0f) + 36.53f;

    int len = snprintf(
        txBuffer,
        sizeof(txBuffer),
        "$GG,%lu,%lu,%lu,%lu,%.1f,%.1f,%.1f,%.2f,%.2f,%.2f,%.1f",
        (unsigned long)sequenceNumber,
        (unsigned long)timestampUs,
        (unsigned long)dtUs,
        (unsigned long)missedPeriodsTotal,
        axMg,
        ayMg,
        azMg,
        gxDps,
        gyDps,
        gzDps,
        tempC
    );

    // Protect buffer before appending checksum.
    if (len <= 0 || len >= (int)sizeof(txBuffer) - 6) {
        return;
    }

    uint8_t checksum = calculateChecksum(txBuffer);

    int suffixLen = snprintf(
        txBuffer + len,
        sizeof(txBuffer) - len,
        "*%02X\r\n",
        checksum
    );

    if (suffixLen <= 0 ||
        len + suffixLen >= (int)sizeof(txBuffer)) {
        return;
    }

    Serial.write(
        (const uint8_t *)txBuffer,
        (size_t)(len + suffixLen)
    );

    sequenceNumber++;
}

// ============================================================
// SETUP
// ============================================================

void setup() {

    Serial.begin(115200);
    delay(1000);

    Serial.println();
    Serial.println("# ========================================================");
    Serial.println("# Gait Guard AI — Physical MPU6050 Acquisition Node");
    Serial.println("# ========================================================");

    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
    Wire.setClock(I2C_FREQ_HZ);
    Wire.setTimeOut(I2C_TIMEOUT_MS);

    delay(100);

    Serial.println("# I2C: SDA=21, SCL=22, 400 kHz");
    Serial.println("# Sensor address: 0x68");

    if (tryInitializeSensor()) {

        sensorDetected = true;

        Serial.println("# [OK] MPU6050 acknowledged and burst read successful.");
        Serial.println("# [OK] Accel +/-4g, Gyro +/-500dps, DLPF Mode 4.");

    } else {

        sensorDetected = false;

        Serial.println("# [WARN] Sensor initialization failed.");
        Serial.println("# Reconnection attempts will continue.");
    }

    Serial.println("# Telemetry:");
    Serial.println("# $GG,<seq>,<time_us>,<dt_us>,<missed_sched>,"
                   "<ax_mg>,<ay_mg>,<az_mg>,"
                   "<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>*<CS>");

    Serial.println("# Target sampling rate: 64 Hz");
    Serial.println("# ========================================================");

    uint32_t now = micros();

    nextSampleTimeUs = now + SAMPLE_INTERVAL_US;
    lastSampleTimeUs = now;
}

// ============================================================
// MAIN ACQUISITION LOOP
// ============================================================

void loop() {

    uint32_t nowUs = micros();

    // --------------------------------------------------------
    // Recovery
    // --------------------------------------------------------

    if (!sensorDetected) {

        if (millis() - lastReconnectAttemptMs >=
            RECONNECT_INTERVAL_MS) {

            lastReconnectAttemptMs = millis();

            if (tryInitializeSensor()) {

                sensorDetected = true;

                uint32_t now = micros();

                nextSampleTimeUs = now + SAMPLE_INTERVAL_US;
                lastSampleTimeUs = now;

                Serial.println(
                    "# [RECONNECTED] MPU6050 acquisition resumed."
                );
            }
        }

        return;
    }

    // --------------------------------------------------------
    // 64 Hz scheduling
    // --------------------------------------------------------

    if ((int32_t)(nowUs - nextSampleTimeUs) < 0) {
        return;
    }

    uint32_t elapsedSinceTarget =
        nowUs - nextSampleTimeUs;

    uint32_t missedPeriods =
        elapsedSinceTarget / SAMPLE_INTERVAL_US;

    if (missedPeriods > 0) {

        missedPeriodsTotal += missedPeriods;

        nextSampleTimeUs +=
            missedPeriods * SAMPLE_INTERVAL_US;
    }

    nextSampleTimeUs += SAMPLE_INTERVAL_US;

    uint32_t actualDtUs =
        nowUs - lastSampleTimeUs;

    lastSampleTimeUs = nowUs;

    // --------------------------------------------------------
    // Read complete six-axis sample
    // --------------------------------------------------------

    int16_t ax, ay, az, temperature;
    int16_t gx, gy, gz;

    if (!readIMU(
        ax, ay, az,
        temperature,
        gx, gy, gz
    )) {

        Serial.println(
            "# [ERROR] MPU6050 burst read failed. Reconnecting."
        );

        sensorDetected = false;
        return;
    }

    // --------------------------------------------------------
    // Emit telemetry
    // --------------------------------------------------------

    transmitSample(
        nowUs,
        actualDtUs,
        ax, ay, az,
        temperature,
        gx, gy, gz
    );
}
