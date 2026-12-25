Unicode true

####
## TuneDesk（mlx-workbench）Windows amd64 NSIS 安装脚本
## 说明：由 scripts/package-windows.sh 准备 resources\ 暂存目录后，
##       通过 `CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean` 调用。
##       wails_tools.nsh 会在执行 wails build -nsis 时自动生成，请勿手动编辑或提交。
####
!include "wails_tools.nsh"

# 暂存资源目录（相对 build/windows/installer/），可通过 -DBUNDLE_STAGE_DIR=... 覆盖
!ifndef BUNDLE_STAGE_DIR
    !define BUNDLE_STAGE_DIR "resources"
!endif

# 自定义中文提示（覆盖 wails_tools.nsh 默认英文提示）
!define WAILS_WIN10_REQUIRED "本软件仅支持 64 位 Windows 10（或 Server 2016）及更高版本。"
!define WAILS_ARCHITECTURE_NOT_SUPPORTED "当前 Windows 架构不受支持，支持范围：${ARCH}"
!define WAILS_INSTALL_WEBVIEW_DETAILPRINT "正在安装 Microsoft Edge WebView2 运行时（如未安装则需联网下载）..."

# 四段式文件与产品版本号
VIProductVersion "${INFO_PRODUCTVERSION}.0"
VIFileVersion    "${INFO_PRODUCTVERSION}.0"

VIAddVersionKey "CompanyName"     "${INFO_COMPANYNAME}"
VIAddVersionKey "FileDescription" "${INFO_PRODUCTNAME} 安装程序"
VIAddVersionKey "ProductVersion"  "${INFO_PRODUCTVERSION}"
VIAddVersionKey "FileVersion"     "${INFO_PRODUCTVERSION}"
VIAddVersionKey "LegalCopyright"  "${INFO_COPYRIGHT}"
VIAddVersionKey "ProductName"     "${INFO_PRODUCTNAME}"

# 启用 HiDPI 支持
ManifestDPIAware true

!include "MUI.nsh"

!define MUI_ICON "..\icon.ico"
!define MUI_UNICON "..\icon.ico"
!define MUI_FINISHPAGE_NOAUTOCLOSE
!define MUI_ABORTWARNING

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_INSTFILES

# 界面语言：优先简体中文，兼容英文回退
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "English"

Name "${INFO_PRODUCTNAME}"
OutFile "..\..\bin\${INFO_PROJECTNAME}-${ARCH}-installer.exe"

!ifdef WAILS_INSTALL_SCOPE
  !if "${WAILS_INSTALL_SCOPE}" == "user"
    InstallDir "$LOCALAPPDATA\Programs\${INFO_PRODUCTNAME}"
  !else
    InstallDir "$PROGRAMFILES64\${INFO_COMPANYNAME}\${INFO_PRODUCTNAME}"
  !endif
!else
  InstallDir "$PROGRAMFILES64\${INFO_COMPANYNAME}\${INFO_PRODUCTNAME}"
!endif

ShowInstDetails show

Function .onInit
   !insertmacro wails.checkArchitecture
FunctionEnd

Section
    !insertmacro wails.setShellContext

    !insertmacro wails.webview2runtime

    SetOutPath $INSTDIR

    !insertmacro wails.files

    # 随安装包释放文档与第三方开源声明到安装根目录
    File "${BUNDLE_STAGE_DIR}\README.md"
    File "${BUNDLE_STAGE_DIR}\THIRD_PARTY_NOTICES.md"

    # 随安装包释放 uv.exe 到 $INSTDIR\resources\bin\uv.exe（与 internal/env.ResolveBundledUVForOS 对齐）
    SetOutPath "$INSTDIR\resources\bin"
    File "${BUNDLE_STAGE_DIR}\bin\uv.exe"

    SetOutPath $INSTDIR

    CreateShortcut "$SMPROGRAMS\${INFO_PRODUCTNAME}.lnk" "$INSTDIR\${PRODUCT_EXECUTABLE}"
    CreateShortCut "$DESKTOP\${INFO_PRODUCTNAME}.lnk" "$INSTDIR\${PRODUCT_EXECUTABLE}"

    !insertmacro wails.associateFiles
    !insertmacro wails.associateCustomProtocols

    !insertmacro wails.writeUninstaller
SectionEnd

Section "uninstall"
    !insertmacro wails.setShellContext

    RMDir /r "$AppData\${PRODUCT_EXECUTABLE}" # 清理 WebView2 DataPath

    # 仅移除程序安装目录；用户数据目录 %LOCALAPPDATA%\MLXWorkbench 会完整保留
    RMDir /r $INSTDIR

    Delete "$SMPROGRAMS\${INFO_PRODUCTNAME}.lnk"
    Delete "$DESKTOP\${INFO_PRODUCTNAME}.lnk"

    !insertmacro wails.unassociateFiles
    !insertmacro wails.unassociateCustomProtocols

    !insertmacro wails.deleteUninstaller
SectionEnd
