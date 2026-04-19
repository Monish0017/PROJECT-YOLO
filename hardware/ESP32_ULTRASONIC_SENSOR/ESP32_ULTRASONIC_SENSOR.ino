/*
 * ESP32 Ultrasonic Sensor Interface for Road Safety System
 * 
 * Connections:
 * - HC-SR04 VCC -> ESP32 5V (or 3.3V)
 * - HC-SR04 GND -> ESP32 GND
 * - HC-SR04 TRIG -> ESP32 GPIO 5
 * - HC-SR04 ECHO -> ESP32 GPIO 18
 * 
 * This code reads distance from ultrasonic sensor and sends to backend via Serial
 */

#define TRIG_PIN 5
#define ECHO_PIN 18

// Timing variables
unsigned long previousMillis = 0;
const long interval = 100;  // Read every 100ms

// Moving average filter
const int numReadings = 5;
int readings[numReadings];
int readIndex = 0;
int total = 0;
int average = 0;

void setup() {
  // Initialize serial communication
  Serial.begin(115200);
  
  // Initialize sensor pins
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT_PULLDOWN);
  
  // Initialize readings array
  for (int i = 0; i < numReadings; i++) {
    readings[i] = 0;
  }
  
  Serial.println("ESP32 Ultrasonic Sensor Ready");
  delay(1000);
}

long measureDistance() {
  // Clear trigger
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  
  // Send 10us pulse
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  
  // Read echo pulse
  long duration = pulseIn(ECHO_PIN, HIGH, 30000);  // 30ms timeout
  
  // Calculate distance in cm
  // Speed of sound = 343 m/s = 0.0343 cm/us
  // Distance = (duration / 2) * 0.0343
  long distance = duration * 0.0343 / 2;
  
  return distance;
}

int getFilteredDistance() {
  // Subtract last reading
  total = total - readings[readIndex];
  
  // Get new reading
  readings[readIndex] = measureDistance();
  
  // Add to total
  total = total + readings[readIndex];
  
  // Advance index
  readIndex = (readIndex + 1) % numReadings;
  
  // Calculate average
  average = total / numReadings;
  
  return average;
}

void loop() {
  unsigned long currentMillis = millis();
  
  if (currentMillis - previousMillis >= interval) {
    previousMillis = currentMillis;
    
    // Get filtered distance
    int distance = getFilteredDistance();
    
    // Validate reading (sensor range: 2cm - 400cm)
    if (distance >= 2 && distance <= 400) {
      // Send to serial
      Serial.print("DISTANCE:");
      Serial.println(distance);
      
      // Optional: Add LED indicator for close objects
      if (distance < 30) {
        // Very close - could add LED or buzzer here
      }
    } else {
      // Invalid reading
      Serial.println("DISTANCE:999");  // 999 indicates out of range
    }
  }
}

/*
 * Alternative configuration for multiple sensors:
 * 
 * If you want to add more ultrasonic sensors (front, rear, sides):
 * 
 * Front Sensor:
 * TRIG_FRONT = 5, ECHO_FRONT = 18
 * 
 * Rear Sensor:
 * TRIG_REAR = 19, ECHO_REAR = 21
 * 
 * Left Sensor:
 * TRIG_LEFT = 22, ECHO_LEFT = 23
 * 
 * Right Sensor:
 * TRIG_RIGHT = 25, ECHO_RIGHT = 26
 * 
 * Modify the code to read all sensors and send:
 * Serial.println("FRONT:120,REAR:85,LEFT:200,RIGHT:150");
 */
