using TestItemRunner

# JET refuses to run on prerelease Julia (nightly)
@run_package_tests filter = ti -> isempty(VERSION.prerelease) || !(:jet_tests in ti.tags)
