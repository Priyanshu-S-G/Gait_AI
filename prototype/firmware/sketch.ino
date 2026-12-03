
#include <WiFi.h>
#include <PubSubClient.h>

// Hardware pins
#define LED_PIN 25
#define BUZZER_PIN 18

// WiFi
const char* WIFI_SSID = "Wokwi-GUEST";
const char* WIFI_PASS = "";

// MQTT
const char* MQTT_SERVER = "test.mosquitto.org";
const int MQTT_PORT = 1883;
const char* MQTT_TOPIC = "gaitguard/demo/ankle-fog-7f3a9c";

WiFiClient espClient;
PubSubClient mqtt(espClient);

unsigned long lastReconnectAttempt = 0;
const unsigned long RECONNECT_INTERVAL = 5000;

bool alertActive = false;

// ----------------------------
// Alert control
// ----------------------------

void setAlert(bool active) {
  if (alertActive == active) return;

  alertActive = active;

  digitalWrite(LED_PIN, active ? HIGH : LOW);

  if (active) {
    tone(BUZZER_PIN, 2000);
    Serial.println(">>> GAIT GUARD: FOG ALERT ACTIVE <<<");
  } else {
    noTone(BUZZER_PIN);
    Serial.println("GAIT GUARD: NORMAL");
  }
}

// ----------------------------
// MQTT callback
// ----------------------------

void callback(char* topic, byte* payload, unsigned int length) {

  if (strcmp(topic, MQTT_TOPIC) != 0) return;

  String message;

  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }

  message.trim();

  Serial.println("\n--- MQTT EVENT ---");
  Serial.print("Topic: ");
  Serial.println(topic);
  Serial.print("Command: ");
  Serial.println(message);

  if (message == "FOG") {
    setAlert(true);
  }
  else if (message == "CLEAR") {
    setAlert(false);
  }
  else {
    Serial.println("Unknown command.");
  }
}

// ----------------------------
// WiFi
// ----------------------------

void connectWiFi() {

  if (WiFi.status() == WL_CONNECTED) return;

  Serial.println("Connecting to WiFi...");

  WiFi.begin(WIFI_SSID, WIFI_PASS, 6);

  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
  }

  Serial.println("\nWiFi connected!");
  Serial.print("IP: ");
  Serial.println(WiFi.localIP());
}

// ----------------------------
// MQTT
// ----------------------------

bool connectMQTT() {

  Serial.println("Connecting to MQTT...");

  String clientId =
    "GaitGuard-ESP32-" + String(random(0xffff), HEX);

  if (mqtt.connect(clientId.c_str())) {

    Serial.println("MQTT CONNECTED!");

    if (mqtt.subscribe(MQTT_TOPIC)) {
      Serial.println("Subscription successful!");
      Serial.println(MQTT_TOPIC);
    } else {
      Serial.println("Subscription failed!");
    }

    return true;

  } else {

    Serial.print("MQTT failed. State: ");
    Serial.println(mqtt.state());

    return false;
  }
}

// ----------------------------
// Setup
// ----------------------------

void setup() {

  Serial.begin(115200);

  pinMode(LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  digitalWrite(LED_PIN, LOW);
  noTone(BUZZER_PIN);

  connectWiFi();

  mqtt.setServer(MQTT_SERVER, MQTT_PORT);
  mqtt.setCallback(callback);
  mqtt.setKeepAlive(30);
  mqtt.setSocketTimeout(10);

  connectMQTT();

  lastReconnectAttempt = millis();
}

// ----------------------------
// Main loop
// ----------------------------

void loop() {

  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  if (!mqtt.connected()) {

    if (millis() - lastReconnectAttempt >=
        RECONNECT_INTERVAL) {

      lastReconnectAttempt = millis();
      connectMQTT();
    }

  } else {

    mqtt.loop();
  }

  delay(5);
}
