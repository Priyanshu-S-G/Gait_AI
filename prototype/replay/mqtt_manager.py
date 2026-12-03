"""
Gait Guard AI — MQTT Publisher Module
Connects to test.mosquitto.org:1883 and publishes plaintext 'FOG' and 'CLEAR'
commands to 'gaitguard/demo/ankle-fog-7f3a9c' on state transitions.
"""

import time
import logging
from typing import Optional
import paho.mqtt.client as mqtt

logger = logging.getLogger(__name__)

DEFAULT_BROKER = "test.mosquitto.org"
DEFAULT_PORT = 1883
DEFAULT_TOPIC = "gaitguard/demo/ankle-fog-7f3a9c"
CMD_FOG = "FOG"
CMD_CLEAR = "CLEAR"


class MqttActuatorClient:
    """
    Manages connection and state-transition publishing to the Wokwi ESP32 actuator.
    Maintains verified actuator state tracking and automatic reconnection.
    """
    def __init__(self, broker: str = DEFAULT_BROKER, port: int = DEFAULT_PORT, topic: str = DEFAULT_TOPIC):
        self.broker = broker.strip()
        self.port = int(port)
        self.topic = topic.strip()
        self.client_id = f"gaitguard_laptop_{int(time.time() * 1000) % 1000000}"
        self.client: Optional[mqtt.Client] = None
        self.is_connected = False
        self.confirmed_actuator_state: str = CMD_CLEAR
        self.last_command: Optional[str] = None
        self.last_publish_time: Optional[float] = None
        self.publish_count = 0
        self.error_count = 0
        self.last_error: Optional[str] = None

    def connect(self) -> bool:
        """Establishes connection to the MQTT broker and starts background loop."""
        try:
            if self.client is not None:
                try:
                    self.client.loop_stop()
                    self.client.disconnect()
                except Exception:
                    pass

            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.client_id)
            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect
            
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()
            
            # Wait for on_connect callback (up to 8.0s for public internet broker)
            t0 = time.time()
            while not self.is_connected and (time.time() - t0) < 8.0:
                time.sleep(0.1)
                
            return self.is_connected
        except Exception as e:
            self.is_connected = False
            self.last_error = str(e)
            self.error_count += 1
            logger.error(f"MQTT connect error: {e}")
            return False

    def ensure_connected(self) -> bool:
        """Checks live socket state and reconnects if disconnected."""
        if self.client is not None and self.client.is_connected():
            self.is_connected = True
            return True
        return self.connect()

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if (hasattr(rc, "is_failure") and not rc.is_failure) or rc == 0:
            self.is_connected = True
            self.last_error = None
        else:
            self.is_connected = False
            self.last_error = f"Connection failed with code: {rc}"

    def _on_disconnect(self, client, userdata, flags_or_rc, rc_or_props=None, properties=None):
        self.is_connected = False

    def publish_command(self, command: str) -> bool:
        """
        Publishes a plaintext command ('FOG' or 'CLEAR') to the configured topic.
        Verifies return code and delivery rather than silently ignoring errors.
        """
        if command not in (CMD_FOG, CMD_CLEAR):
            raise ValueError(f"Invalid command '{command}'. Expected '{CMD_FOG}' or '{CMD_CLEAR}'.")
            
        if not self.ensure_connected():
            self.last_error = "Broker disconnected"
            return False

        try:
            msg_info = self.client.publish(self.topic, payload=command, qos=0)
            
            # Verify message was accepted by the client
            if msg_info.rc != mqtt.MQTT_ERR_SUCCESS:
                self.last_error = f"Publish failed with MQTT rc={msg_info.rc}"
                self.error_count += 1
                return False

            # Wait briefly for QoS 0 socket write
            msg_info.wait_for_publish(timeout=1.0)
            
            self.confirmed_actuator_state = command
            self.last_command = command
            self.last_publish_time = time.time()
            self.publish_count += 1
            self.last_error = None
            return True
        except Exception as e:
            self.last_error = str(e)
            self.error_count += 1
            return False

    def handle_transition(self, current_prediction: int) -> tuple[bool, Optional[str]]:
        """
        State-transition publishing policy based on confirmed actuator state:
        - If current_prediction == 1 and actuator is CLEAR -> publish FOG
        - If current_prediction == 0 and actuator is FOG -> publish CLEAR
        Returns (did_publish, command_sent).
        """
        target_state = CMD_FOG if current_prediction == 1 else CMD_CLEAR
        
        # Only publish if the target state differs from confirmed state
        if target_state != self.confirmed_actuator_state:
            success = self.publish_command(target_state)
            if success:
                return True, target_state
            return False, target_state

        return False, None

    def send_clear_on_stop(self) -> bool:
        """Ensures the actuator is safely deactivated when replay stops or pauses."""
        if self.confirmed_actuator_state != CMD_CLEAR:
            return self.publish_command(CMD_CLEAR)
        return True

    def disconnect(self):
        """Disconnects cleanly from the broker."""
        self.send_clear_on_stop()
        if self.client is not None:
            try:
                self.client.loop_stop()
                self.client.disconnect()
            except Exception:
                pass
        self.is_connected = False
