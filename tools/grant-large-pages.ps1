#Requires -RunAsAdministrator
# tensorhive: grant SeLockMemoryPrivilege ("Lock pages in memory") to the user.
# Run ONCE elevated (right-click PowerShell -> Run as administrator):
#   powershell -ExecutionPolicy Bypass -File tools\grant-large-pages.ps1
# Then REBOOT (or sign out/in) - token rights apply only at logon.

param(
    [string]$Account = "$env:USERDOMAIN\$env:USERNAME"
)

$ErrorActionPreference = 'Stop'
Write-Output "Granting SeLockMemoryPrivilege to: $Account"

$source = @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class LsaRights
{
    [StructLayout(LayoutKind.Sequential)]
    public struct LSA_UNICODE_STRING
    {
        public ushort Length;
        public ushort MaximumLength;
        public IntPtr Buffer;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct LSA_OBJECT_ATTRIBUTES
    {
        public int Length;
        public IntPtr RootDirectory;
        public IntPtr ObjectName;
        public uint Attributes;
        public IntPtr SecurityDescriptor;
        public IntPtr SecurityQualityOfService;
    }

    [DllImport("advapi32.dll")]
    public static extern uint LsaOpenPolicy(
        IntPtr SystemName,
        ref LSA_OBJECT_ATTRIBUTES ObjectAttributes,
        uint DesiredAccess,
        out IntPtr PolicyHandle);

    [DllImport("advapi32.dll")]
    public static extern uint LsaAddAccountRights(
        IntPtr PolicyHandle,
        IntPtr AccountSid,
        IntPtr AccountRights,
        int CountOfRights);

    [DllImport("advapi32.dll")]
    public static extern int LsaClose(IntPtr PolicyHandle);

    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern bool LookupAccountNameW(
        string lpSystemName,
        string lpAccountName,
        byte[] Sid,
        ref int cbSid,
        StringBuilder ReferencedDomainName,
        ref int cchReferencedDomainName,
        out int peUse);

    [DllImport("kernel32.dll")]
    public static extern IntPtr LocalAlloc(uint uFlags, UIntPtr uBytes);

    [DllImport("kernel32.dll")]
    public static extern IntPtr LocalFree(IntPtr hMem);

    public static string Grant(string account, string privilege)
    {
        // 1. resolve account name -> SID bytes
        int cbSid = 0;
        int cbDom = 0;
        int use;
        LookupAccountNameW(null, account, null, ref cbSid, null, ref cbDom, out use);
        if (cbSid <= 0)
            return "FAIL: cannot resolve account '" + account + "'";
        byte[] sid = new byte[cbSid];
        var dom = new StringBuilder(cbDom);
        if (!LookupAccountNameW(null, account, sid, ref cbSid, dom, ref cbDom, out use))
            return "FAIL: LookupAccountName error " + Marshal.GetLastWin32Error();

        // 2. open the local LSA policy with enough access to add rights
        const uint POLICY_ALL_ACCESS = 0x00F0FFF;
        var attrs = new LSA_OBJECT_ATTRIBUTES();
        attrs.Length = Marshal.SizeOf(typeof(LSA_OBJECT_ATTRIBUTES));
        IntPtr policy;
        uint st = LsaOpenPolicy(IntPtr.Zero, ref attrs, POLICY_ALL_ACCESS, out policy);
        if (st != 0)
            return "FAIL: LsaOpenPolicy NTSTATUS 0x" + st.ToString("X8") + " (running as administrator?)";

        try
        {
            // 3. marshal the privilege name as LSA_UNICODE_STRING array
            IntPtr strBuf = Marshal.StringToHGlobalUni(privilege);
            int strLen = privilege.Length * 2;
            var lus = new LSA_UNICODE_STRING();
            lus.Length = (ushort)strLen;
            lus.MaximumLength = (ushort)(strLen + 2);
            lus.Buffer = strBuf;
            int lusSize = Marshal.SizeOf(typeof(LSA_UNICODE_STRING));
            IntPtr rights = LocalAlloc(0x0040 /*LPTR*/, (UIntPtr)lusSize);
            Marshal.StructureToPtr(lus, rights, false);

            IntPtr sidPinned = Marshal.AllocHGlobal(sid.Length);
            Marshal.Copy(sid, 0, sidPinned, sid.Length);
            try
            {
                st = LsaAddAccountRights(policy, sidPinned, rights, 1);
                if (st != 0)
                    return "FAIL: LsaAddAccountRights NTSTATUS 0x" + st.ToString("X8");
            }
            finally
            {
                Marshal.FreeHGlobal(sidPinned);
                Marshal.FreeHGlobal(strBuf);
                LocalFree(rights);
            }
        }
        finally
        {
            LsaClose(policy);
        }
        return "OK";
    }
}
'@

Add-Type -TypeDefinition $source -Language CSharp
$result = [LsaRights]::Grant($Account, "SeLockMemoryPrivilege")
Write-Output $result

if ($result -eq "OK") {
    Write-Output ""
    Write-Output "Right granted. IMPORTANT: it enters the process token only at logon."
    Write-Output "Reboot (or sign out and back in), then verify with:"
    Write-Output "  whoami /priv | findstr LockMemory"
    Write-Output "After that tensorhive will print '[tier] arena allocated with large pages'"
    Write-Output "at startup when run with TENSORHIVE_RAMTIER=1."
}
