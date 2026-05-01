# B200 Machine VPN Connection Setup Guide

This guide provides step-by-step instructions to connect to the B200 machine via VPN.

## 📋 Prerequisites

- Administrative access to your computer
- Internet connection
- VPN client software

## 🚀 Installation Steps

### Step 1: Download and Install VPN Client

1. Download the VPN client from: [VPN Installer](https://drive.google.com/file/d/1VEJ8qbiWf6vb7KDOGiMtRajl7VcS-BQq/view?usp=sharing)
2. Run the installer and follow the installation wizard
3. Launch the VPN application after installation

### Step 2: VPN Configuration

1. **Select Connection Type**
   - Choose **IPsec VPN** from the available options

2. **Connection Details**
   - **Connection Name**: Enter a descriptive name (e.g., "B200 Machine")
   - **Remote Gateway**: `103.167.217.130`

3. **Authentication Settings**
   - **Authentication Method**: Select "Pre-shared Key"
   - **Pre-shared Key**: `password`

4. **Save Configuration**
   - Click the "Save" button to store the configuration

### Step 3: Connect to VPN

1. **Authentication Credentials**
   ```
   Username: dosen
   Password: dosen2020@itdel
   ```

2. **Establish Connection**
   - Enter the credentials when prompted
   - Click "Connect" to establish the VPN connection

## ✅ Connection Verification

After successful connection, you should see:
- VPN status indicator showing "Connected"
- Access to B200 machine resources
- Network traffic routing through the VPN

## Access your jupyter notebook using link given before. ex: 172.22.22.23:32280

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Connection timeout | Verify internet connection and try again |
| Authentication failed | Double-check username and password |
| Gateway unreachable | Confirm the remote gateway address |

## 📞 Support

If you encounter any issues during setup or connection:
- Contact IT support
- Verify firewall settings
- Check if VPN service is running

## 🔒 Security Notes

- Keep your credentials secure and confidential
- Disconnect VPN when not in use
- Do not share VPN access with unauthorized users

---

**Last Updated**: March 2026  
**Version**: 1.0
