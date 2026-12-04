# ParkSmart product overview

ParkSmart is the fictional product that caselink uses as its example domain. Everything here is invented for
teaching.

## 1. Product description

**ParkSmart** is an integrated hardware and software system that monitors parking space availability in parking
facilities. Occupancy sensors detect whether individual spaces are occupied or available and send this to a
central application. The system updates availability dashboards, monitors equipment health, keeps historical
records, and raises alerts for capacity thresholds or equipment failures.

## 2. Intended use and users

ParkSmart helps drivers find available spaces and helps facility staff manage parking operations.

- **Drivers:** view available parking spaces.
- **Parking operators:** monitor occupancy and system status.
- **System administrators:** configure spaces, sensors and alerts.
- **Maintenance technicians:** identify and troubleshoot equipment failures.

## 3. System architecture

ParkSmart combines hardware, embedded software, application software and a database.

- **Occupancy sensors:** detect vehicle presence.
- **Sensor controllers:** process sensor readings.
- **Wireless gateway:** transmits sensor information.
- **Parking Management Application:** processes occupancy data and manages system functionality.
- **Database:** stores occupancy information and historical records.
- **Driver and administrator dashboards:** show availability, equipment status and alerts.

For demonstrations, the hardware can be simulated with Python.

## 4. Core functionality

| Function | Description |
|---|---|
| Parking monitoring | Tracks each space as Available, Occupied or Unknown. |
| Real-time updates | Updates availability when occupancy changes. |
| Availability dashboard | Shows available spaces by floor and facility. |
| Capacity monitoring | Calculates occupancy rates and identifies capacity thresholds. |
| Sensor health monitoring | Detects malfunctioning sensors and communication failures. |
| Parking history | Records occupancy changes for analysis and troubleshooting. |
| Administrative configuration | Lets authorized users configure spaces, sensors and alerts. |
| System alerts | Notifies about capacity limits and equipment failures. |

## 5. Example operating environment

A representative installation is a **three-floor garage with 60 spaces**, each with an occupancy sensor. When a
vehicle enters or leaves a space:

1. The sensor detects the change.
2. The sensor controller and gateway transmit it.
3. The application processes and records the new status.
4. The dashboard shows the current availability.

If a sensor stops communicating, its space is shown as **Unknown**, never as available.

## 6. Requirements management

| Level | Description |
|---|---|
| User needs | What drivers, operators and administrators need the system to do. |
| System requirements | Expected behavior of the integrated product. |
| Hardware requirements | Responsibilities of sensors, controllers and communication equipment. |
| Software requirements | Application processing, monitoring, validation and alert functionality. |
| Interface requirements | Interactions between hardware and software components. |

**Traceability:** user need → system requirement → hardware/software requirement → verification test.

This supports requirements decomposition, hardware/software allocation, and verification of both components and
the integrated system.

## Summary

ParkSmart is a simulated smart parking management system. It is a small but realistic example of an integrated
hardware/software product, and it is the source of the support tickets and cases that caselink retrieves over.
