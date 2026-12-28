#include <NewPing.h>
#include <stdlib.h>

constexpr uint8_t LEFT_IN1_PIN  = 6;
constexpr uint8_t LEFT_IN2_PIN  = 5;
constexpr uint8_t LEFT_PWM_PIN  = 4;

constexpr uint8_t RIGHT_IN1_PIN = 10;
constexpr uint8_t RIGHT_IN2_PIN = 9;
constexpr uint8_t RIGHT_PWM_PIN = 8;

constexpr uint8_t STANDBY_PIN   = 7;

constexpr uint8_t SONAR_TRIGGER_PIN = 13;
constexpr uint8_t SONAR_ECHO_PIN    = 12;

constexpr unsigned int MAX_DISTANCE_CM = 200;
constexpr unsigned int STOP_DISTANCE_CM = 30;
constexpr unsigned int CLEAR_DISTANCE_CM = 35;

constexpr unsigned long SONAR_INTERVAL_MS = 50;

constexpr unsigned long SERIAL_BAUD_RATE = 115200;

constexpr unsigned long COMMAND_TIMEOUT_MS = 350;

constexpr int MAX_PWM = 120;

constexpr size_t COMMAND_BUFFER_SIZE = 32;

NewPing sonar(
    SONAR_TRIGGER_PIN,
    SONAR_ECHO_PIN,
    MAX_DISTANCE_CM
);

char commandBuffer[COMMAND_BUFFER_SIZE];
size_t commandIndex = 0;

int requestedLeftSpeed  = 0;
int requestedRightSpeed = 0;

int appliedLeftSpeed  = 0;
int appliedRightSpeed = 0;

unsigned int distanceCm = 0;

unsigned long lastCommandTimeMs = 0;
unsigned long lastSonarTimeMs = 0;

bool receivedValidCommand = false;
bool obstacleDetected = false;

void setMotor(
    uint8_t in1Pin,
    uint8_t in2Pin,
    uint8_t pwmPin,
    int speed
) {
    speed = constrain(speed, -MAX_PWM, MAX_PWM);

    if (speed > 0) {
        digitalWrite(in1Pin, HIGH);
        digitalWrite(in2Pin, LOW);
        analogWrite(pwmPin, speed);
    }
    else if (speed < 0) {
        digitalWrite(in1Pin, LOW);
        digitalWrite(in2Pin, HIGH);
        analogWrite(pwmPin, -speed);
    }
    else {
        digitalWrite(in1Pin, LOW);
        digitalWrite(in2Pin, LOW);
        analogWrite(pwmPin, 0);
    }
}

void applyMotorSpeeds(int leftSpeed, int rightSpeed) {
    leftSpeed  = constrain(leftSpeed, -MAX_PWM, MAX_PWM);
    rightSpeed = constrain(rightSpeed, -MAX_PWM, MAX_PWM);

    if (
        leftSpeed == appliedLeftSpeed &&
        rightSpeed == appliedRightSpeed
    ) {
        return;
    }

    setMotor(
        LEFT_IN1_PIN,
        LEFT_IN2_PIN,
        LEFT_PWM_PIN,
        leftSpeed
    );

    setMotor(
        RIGHT_IN1_PIN,
        RIGHT_IN2_PIN,
        RIGHT_PWM_PIN,
        rightSpeed
    );

    appliedLeftSpeed  = leftSpeed;
    appliedRightSpeed = rightSpeed;
}

void stopMotors() {
    applyMotorSpeeds(0, 0);
}

bool parseMotorCommand(
    const char* command,
    int& leftSpeed,
    int& rightSpeed
) {
    if (command[0] != 'L') {
        return false;
    }

    char* parseEnd = nullptr;

    long parsedLeft = strtol(
        command + 1,
        &parseEnd,
        10
    );

    if (
        parseEnd == command + 1 ||
        *parseEnd != 'R'
    ) {
        return false;
    }

    const char* rightNumberStart = parseEnd + 1;

    long parsedRight = strtol(
        rightNumberStart,
        &parseEnd,
        10
    );

    if (parseEnd == rightNumberStart) {
        return false;
    }

    if (*parseEnd != '\0') {
        return false;
    }

    parsedLeft  = constrain(parsedLeft, -MAX_PWM, MAX_PWM);
    parsedRight = constrain(parsedRight, -MAX_PWM, MAX_PWM);

    leftSpeed  = static_cast<int>(parsedLeft);
    rightSpeed = static_cast<int>(parsedRight);

    return true;
}

void readSerialCommands() {
    while (Serial.available() > 0) {
        char receivedChar = Serial.read();

        if (receivedChar == '\n') {
            commandBuffer[commandIndex] = '\0';

            int newLeftSpeed = 0;
            int newRightSpeed = 0;

            if (
                parseMotorCommand(
                    commandBuffer,
                    newLeftSpeed,
                    newRightSpeed
                )
            ) {
                requestedLeftSpeed  = newLeftSpeed;
                requestedRightSpeed = newRightSpeed;

                lastCommandTimeMs = millis();
                receivedValidCommand = true;
            }

            commandIndex = 0;
        }
        else if (receivedChar == '\r') {
        }
        else {
            if (commandIndex < COMMAND_BUFFER_SIZE - 1) {
                commandBuffer[commandIndex] = receivedChar;
                commandIndex++;
            }
            else {
                commandIndex = 0;
                receivedValidCommand = false;

                requestedLeftSpeed  = 0;
                requestedRightSpeed = 0;

                stopMotors();
            }
        }
    }
}

void updateSonar() {
    unsigned long currentTimeMs = millis();

    if (
        currentTimeMs - lastSonarTimeMs <
        SONAR_INTERVAL_MS
    ) {
        return;
    }

    lastSonarTimeMs = currentTimeMs;

    unsigned int newDistanceCm = sonar.ping_cm();

    if (newDistanceCm == 0) {
        return;
    }

    distanceCm = newDistanceCm;

    if (!obstacleDetected) {
        if (distanceCm <= STOP_DISTANCE_CM) {
            obstacleDetected = true;
        }
    }
    else {
        if (distanceCm >= CLEAR_DISTANCE_CM) {
            obstacleDetected = false;
        }
    }
}

void updateMotorControl() {
    unsigned long currentTimeMs = millis();

    bool commandTimedOut =
        !receivedValidCommand ||
        currentTimeMs - lastCommandTimeMs >
            COMMAND_TIMEOUT_MS;

    if (obstacleDetected || commandTimedOut) {
        stopMotors();
        return;
    }

    applyMotorSpeeds(
        requestedLeftSpeed,
        requestedRightSpeed
    );
}

void setup() {
    pinMode(LEFT_IN1_PIN, OUTPUT);
    pinMode(LEFT_IN2_PIN, OUTPUT);
    pinMode(LEFT_PWM_PIN, OUTPUT);

    pinMode(RIGHT_IN1_PIN, OUTPUT);
    pinMode(RIGHT_IN2_PIN, OUTPUT);
    pinMode(RIGHT_PWM_PIN, OUTPUT);

    pinMode(STANDBY_PIN, OUTPUT);

    digitalWrite(STANDBY_PIN, HIGH);

    Serial.begin(SERIAL_BAUD_RATE);

    setMotor(
        LEFT_IN1_PIN,
        LEFT_IN2_PIN,
        LEFT_PWM_PIN,
        0
    );

    setMotor(
        RIGHT_IN1_PIN,
        RIGHT_IN2_PIN,
        RIGHT_PWM_PIN,
        0
    );
}

void loop() {
    readSerialCommands();
    updateSonar();
    updateMotorControl();
}