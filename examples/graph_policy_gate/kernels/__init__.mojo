# SPDX-License-Identifier: Apache-2.0
# Marker so the MAX graph compiler treats this directory as a kernel package.
# The Python side passes it via Graph(..., custom_extensions=[<this dir>]); MAX
# compiles the @compiler.register'd ops in here when the graph is built.
