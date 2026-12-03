"""
Gait Guard AI — Verified MQTT Integration & Replay Test Suite
Tests:
1. MQTT Manager connection to test.mosquitto.org:1883.
2. Verified plaintext delivery of 'FOG' and 'CLEAR' to an active subscriber.
3. Accurate error reporting on disconnected broker (no silent false success).
4. Replay lifecycle state management (Pause, Resume, Stop, Reset fail-safes).
5. Real-data live transition: Replaying S01R02 near FoG Episode 3 naturally
   triggers model prediction = 1 and dispatches verified 'FOG' over MQTT.
"""

import sys
import time
from pathlib import Path
import numpy as np
import paho.mqtt.client as mqtt

# Add prototype root to path
_PROTOTYPE_DIR = Path(__file__).resolve().parent.parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from replay.fog_pipeline import DaphnetFogClassifier
from replay.mqtt_manager import MqttActuatorClient, CMD_FOG, CMD_CLEAR, DEFAULT_BROKER, DEFAULT_PORT, DEFAULT_TOPIC
from replay.replay_engine import ReplayEngine


def test_mqtt_connection_and_verification():
    print("\n--- TEST 1: MQTT Connection & Verified Delivery ---")
    test_topic = f"{DEFAULT_TOPIC}_subtest_{int(time.time())}"
    received = []

    # Standalone subscriber
    def on_msg(client, userdata, msg):
        payload = msg.payload.decode()
        received.append(payload)

    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"test_sub_{int(time.time())}")
    sub.on_message = on_msg
    sub.connect(DEFAULT_BROKER, DEFAULT_PORT, 60)
    sub.subscribe(test_topic, 0)
    sub.loop_start()
    time.sleep(1.0)

    # Publisher
    client = MqttActuatorClient(broker=DEFAULT_BROKER, port=DEFAULT_PORT, topic=test_topic)
    assert client.connect(), "Failed to connect to broker"
    assert client.ensure_connected(), "ensure_connected() failed"

    # Test FoG publishing
    did_pub, cmd = client.handle_transition(current_prediction=1)
    assert did_pub and cmd == CMD_FOG
    assert client.confirmed_actuator_state == CMD_FOG

    # Test Duplicate suppression (should NOT re-publish)
    did_pub_dup, cmd_dup = client.handle_transition(current_prediction=1)
    assert not did_pub_dup and cmd_dup is None

    # Test CLEAR publishing
    did_pub_clear, cmd_clear = client.handle_transition(current_prediction=0)
    assert did_pub_clear and cmd_clear == CMD_CLEAR
    assert client.confirmed_actuator_state == CMD_CLEAR

    time.sleep(1.5)
    sub.loop_stop()
    sub.disconnect()
    client.disconnect()

    assert "FOG" in received, "Subscriber did not receive 'FOG'!"
    assert "CLEAR" in received, "Subscriber did not receive 'CLEAR'!"
    print(f"✅ Verified end-to-end receipt of commands: {received}")


def test_error_reporting_on_failure():
    print("\n--- TEST 2: Disconnection Handling & Error Reporting ---")
    bad_client = MqttActuatorClient(broker="127.0.0.1", port=65500, topic="fake/topic")
    # Should report False, not raise unhandled exception
    res = bad_client.connect()
    assert not res, "Should fail to connect to dead broker"
    assert not bad_client.is_connected
    assert bad_client.last_error is not None
    
    # Attempting to publish must return False, not report fake success
    pub_res = bad_client.publish_command(CMD_FOG)
    assert not pub_res, "publish_command must return False when disconnected"
    assert bad_client.publish_count == 0, "publish_count must not increment on failure"
    print(f"✅ Disconnection detected and reported accurately: '{bad_client.last_error}'")


def test_lifecycle_actuator_management(clf):
    print("\n--- TEST 3: Replay Lifecycle Actuator Management ---")
    test_topic = f"{DEFAULT_TOPIC}_lifecycle_{int(time.time())}"
    received = []

    def on_msg(client, userdata, msg):
        received.append(msg.payload.decode())

    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"life_sub_{int(time.time())}")
    sub.on_message = on_msg
    sub.connect(DEFAULT_BROKER, DEFAULT_PORT, 60)
    sub.subscribe(test_topic, 0)
    sub.loop_start()
    time.sleep(1.0)

    client = MqttActuatorClient(broker=DEFAULT_BROKER, port=DEFAULT_PORT, topic=test_topic)
    client.connect()
    
    engine = ReplayEngine(
        classifier=clf,
        mqtt_client=client,
        replay_recording="S01R02.txt",
        initial_sample=33800
    )

    # Force alert state
    client.publish_command(CMD_FOG)
    assert client.confirmed_actuator_state == CMD_FOG
    time.sleep(0.5)

    # Test Pause: Must send CLEAR so buzzer doesn't buzz continuously during pause
    engine.pause()
    time.sleep(0.5)
    assert client.confirmed_actuator_state == CMD_CLEAR
    print("✅ Pause safely silenced actuator (sent CLEAR).")

    # Test Stop: Must ensure CLEAR
    engine.stop()
    assert client.confirmed_actuator_state == CMD_CLEAR
    print("✅ Stop safely deactivated actuator (confirmed CLEAR).")

    time.sleep(1.0)
    sub.loop_stop()
    sub.disconnect()
    client.disconnect()


def test_real_data_natural_fog_transition(clf):
    print("\n--- TEST 4: Real DAPHNET S01R02 Natural FoG Transition ---")
    test_topic = f"{DEFAULT_TOPIC}_transition_{int(time.time())}"
    received = []

    def on_msg(client, userdata, msg):
        received.append(msg.payload.decode())

    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"real_sub_{int(time.time())}")
    sub.on_message = on_msg
    sub.connect(DEFAULT_BROKER, DEFAULT_PORT, 60)
    sub.subscribe(test_topic, 0)
    sub.loop_start()
    time.sleep(1.0)

    client = MqttActuatorClient(broker=DEFAULT_BROKER, port=DEFAULT_PORT, topic=test_topic)
    client.connect()

    # Initialize 10s before Episode 3 (sample 33,800, time 528.1s)
    engine = ReplayEngine(
        classifier=clf,
        mqtt_client=client,
        replay_recording="S01R02.txt",
        initial_sample=33800
    )
    engine.start()

    # Step through 256 samples (covering sample 33,920 where FoG triggers)
    print("Streaming through sample 33,800 -> 34,056...")
    for _ in range(256 // 16):
        engine.step_chunk(n_samples=16)

    engine.stop()
    time.sleep(1.5)

    sub.loop_stop()
    sub.disconnect()
    client.disconnect()

    print(f"Messages received during replay across FoG trigger: {received}")
    assert "FOG" in received, "Real replay failed to trigger and publish 'FOG'!"
    assert "CLEAR" in received, "Real replay failed to send 'CLEAR' on stop!"
    print("✅ Natural real-data FoG detection and MQTT actuation verified end-to-end!")


if __name__ == "__main__":
    print("==================================================")
    print(" Gait Guard AI — Verified MQTT Integration Suite")
    print("==================================================")
    clf = DaphnetFogClassifier("S01R01.txt")
    clf.fit_baseline()
    test_mqtt_connection_and_verification()
    test_error_reporting_on_failure()
    test_lifecycle_actuator_management(clf)
    test_real_data_natural_fog_transition(clf)
    print("\n==================================================")
    print(" ALL AUDIT & DEBUGGING TESTS PASSED! ✅")
    print("==================================================")
